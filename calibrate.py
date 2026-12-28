"""Calibrate the four zero-shot signals into an AI probability on the RAID benchmark (Dugan et al., ACL 2024).

    python calibrate.py            # fetch samples, score, fit, write textforensics/calibration.json

Fits logistic regression on (Binoculars, Fast-DetectGPT per token, log perplexity, GLTR top-10) using
human vs chat-model text, then reports held-out accuracy, FPR and TPR, plus TPR on paraphrased AI text.
"""
import json
import math
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from textforensics.analysis import analyze_document, features

API = "https://datasets-server.huggingface.co/filter"
AI_MODELS = ["gpt4", "chatgpt", "llama-chat", "mistral-chat", "cohere-chat", "mpt-chat"]
DOMAINS = ["abstracts", "books", "news", "poetry", "recipes", "reddit", "reviews", "wiki"]
CACHE = Path(".calibration_cache.json")
OUT = Path("textforensics/calibration.json")
P_AI, P_HUMAN = 0.8, 0.2   # verdict bands


def fetch(where, n, rng):
    q = {"dataset": "liamdugan/raid", "config": "raid", "split": "train", "where": where,
         "offset": rng.randrange(0, 2000), "length": n}
    for attempt in range(4):  # the HF datasets-server returns sporadic 500s
        try:
            with urllib.request.urlopen(f"{API}?{urllib.parse.urlencode(q)}", timeout=60) as r:
                return [row["row"]["generation"][:2000] for row in json.load(r)["rows"]]
        except OSError as exc:
            print(f"  retry {attempt + 1} ({exc})", file=sys.stderr)
            time.sleep(2 ** attempt)
    return []


def collect(rng):
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    data = {"human": [], "ai": [], "ai_paraphrase": []}
    for d in DOMAINS:
        print("fetching", d, file=sys.stderr)
        data["human"] += fetch(f"\"model\"='human' AND \"attack\"='none' AND \"domain\"='{d}'", 40, rng)
        for m in AI_MODELS:
            data["ai"] += fetch(f"\"model\"='{m}' AND \"attack\"='none' AND \"domain\"='{d}'", 7, rng)
            data["ai_paraphrase"] += fetch(f"\"model\"='{m}' AND \"attack\"='paraphrase' AND \"domain\"='{d}'", 2, rng)
    CACHE.write_text(json.dumps(data))
    return data


def score(texts):
    out = []
    for i, t in enumerate(texts):
        if i % 50 == 0:
            print(f"  scoring {i}/{len(texts)}", file=sys.stderr)
        f = features(analyze_document(t)["document"])
        if f is not None:
            out.append(f)
    return np.array(out)


def fit_logreg(X, y, l2=1e-2, steps=3000, lr=0.1):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w -= lr * (X.T @ (p - y) / len(y) + l2 * w)
        b -= lr * (p - y).mean()
    return w, b


def auroc(pos, neg):
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def main():
    rng = random.Random(0)
    data = collect(rng)
    H, A, AP = score(data["human"]), score(data["ai"]), score(data["ai_paraphrase"])
    X, y = np.vstack([H, A]), np.r_[np.zeros(len(H)), np.ones(len(A))]
    idx = np.random.default_rng(0).permutation(len(y))
    tr, te = idx[: int(0.6 * len(y))], idx[int(0.6 * len(y)):]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    w, b = fit_logreg((X[tr] - mu) / sd, y[tr])
    prob = lambda M: 1 / (1 + np.exp(-(((M - mu) / sd) @ w + b)))
    p_te, y_te, p_ap = prob(X[te]), y[te], prob(AP)
    h, a = p_te[y_te == 0], p_te[y_te == 1]
    metrics = {
        "n_train": int(len(tr)), "n_test_human": int(len(h)), "n_test_ai": int(len(a)), "n_paraphrase": int(len(p_ap)),
        "auroc": round(auroc(a, h), 3),
        "accuracy_at_0.5": round(float(((p_te >= 0.5) == y_te).mean()), 3),
        "human_flagged_likely_ai": round(float((h >= P_AI).mean()), 3),
        "ai_flagged_likely_ai": round(float((a >= P_AI).mean()), 3),
        "ai_flagged_likely_human": round(float((a <= P_HUMAN).mean()), 3),
        "human_flagged_likely_human": round(float((h <= P_HUMAN).mean()), 3),
        "paraphrased_ai_flagged_likely_ai": round(float((p_ap >= P_AI).mean()), 3),
        "inconclusive_share": round(float(((p_te > P_HUMAN) & (p_te < P_AI)).mean()), 3),
    }
    OUT.write_text(json.dumps({
        "dataset": "RAID train (liamdugan/raid), attack=none; models " + ", ".join(AI_MODELS),
        "features": ["binoculars", "fast_detectgpt_per_token", "log_perplexity", "gltr_top10"],
        "mean": mu.tolist(), "std": sd.tolist(), "weights": w.tolist(), "bias": float(b),
        "bands": {"likely_ai": P_AI, "likely_human": P_HUMAN}, "held_out": metrics}, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
