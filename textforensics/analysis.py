"""Zero-shot machine-text signals, all from one forward pass per model.

  * Binoculars (perplexity / cross-perplexity)  — Hans et al. 2024, ICML
  * Fast-DetectGPT analytic curvature           — Bao et al. 2024, ICLR
  * Perplexity, GLTR top-10 share + heatmap     — Gehrmann et al. 2019 (GLTR)

Removed as unreliable (see reports/Reliable AI text detection.md): the unvalidated RoBERTa classifier
(generic RoBERTa detectors showed 30-78% FPR, NBER WP 34223), the heuristic DetectGPT/NPR word-swap test,
burstiness / sentence-length CV (no peer-reviewed validation), LRR (superseded) and MATTR (descriptive only).
"""
import csv
import html
import io
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

MIN_TOKENS = 20        # paragraphs below this are not scored at all
MIN_DOC_TOKENS = 150   # documents below this get an "unreliable" warning


def split_paragraphs(text: str) -> List[str]:
    # Preserve meaningful paragraph boundaries; collapse single line wraps within a paragraph.
    out = []
    for chunk in re.split(r"\n\s*\n+", text.strip()):
        cleaned = re.sub(r"\s+", " ", chunk).strip()
        if cleaned:
            out.append(cleaned)
    return out


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@lru_cache(maxsize=4)
def load_causal(name: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
    return tok, model


def token_stats(obs_logits, perf_logits, targets) -> Dict[str, list]:
    """Per-token statistics. logits: [T, V] predicting targets: [T]."""
    import torch
    lp_obs = torch.log_softmax(obs_logits.float(), -1)
    lp_perf = lp_obs if perf_logits is None else torch.log_softmax(perf_logits.float(), -1)
    p_obs = lp_obs.exp()
    t = targets.unsqueeze(-1)
    logp = lp_obs.gather(-1, t).squeeze(-1)
    perf_logp = lp_perf.gather(-1, t).squeeze(-1)
    rank = (lp_obs > logp.unsqueeze(-1)).sum(-1) + 1
    # Binoculars cross-entropy: observer probs vs performer log-probs.
    # Fast-DetectGPT (sampling=observer, scoring=performer): mean = -xent, var below.
    xent = -(p_obs * lp_perf).sum(-1)
    var = (p_obs * lp_perf.pow(2)).sum(-1) - xent.pow(2)
    return {k: v.cpu().tolist() for k, v in dict(
        logp=logp, perf_logp=perf_logp, rank=rank, xent=xent, var=var).items()}


def score_tokens(text, tok, obs, perf, max_tokens, device) -> List[Dict[str, Any]]:
    """Score every token (except the first of each window) of `text` with observer/performer models."""
    import torch
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    tokens = []
    # ponytail: non-overlapping windows lose context at window starts; use strided windows if that matters.
    for start in range(0, len(ids), max_tokens):
        win = torch.tensor([ids[start:start + max_tokens]], device=device)
        if win.shape[1] < 2:
            continue
        with torch.no_grad():
            o = obs(win).logits[0, :-1]
            p = perf(win).logits[0, :-1] if perf is not obs else None
        if p is not None and p.shape[-1] != o.shape[-1]:
            raise ValueError("Observer and performer models must share a tokenizer/vocabulary.")
        stats = token_stats(o, p, win[0, 1:])
        for j in range(win.shape[1] - 1):
            s, e = offsets[start + j + 1]
            tokens.append({"start": s, "end": e, **{k: v[j] for k, v in stats.items()}})
    return tokens


def summarize(tokens: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(tokens)
    if n < 2:
        return {}
    logp = sum(t["logp"] for t in tokens) / n
    perf_nll = -sum(t["perf_logp"] for t in tokens) / n
    xent = sum(t["xent"] for t in tokens) / n
    var = sum(max(t["var"], 0.0) for t in tokens)
    return {
        "token_count": n,
        "perplexity": round(math.exp(min(50, -logp)), 3),
        "gltr_top10": round(sum(t["rank"] <= 10 for t in tokens) / n, 3),
        "fast_detectgpt": round(n * (xent - perf_nll) / math.sqrt(var), 4) if var > 0 else None,
        "binoculars": round(perf_nll / xent, 4) if xent > 0 else None,
    }


def features(m):
    """Length-normalised feature vector for calibration (Fast-DetectGPT grows with sqrt(tokens))."""
    if m.get("binoculars") is None or m.get("fast_detectgpt") is None or not m.get("token_count"):
        return None
    return [m["binoculars"], m["fast_detectgpt"] / math.sqrt(m["token_count"]),
            math.log(m["perplexity"]), m["gltr_top10"]]


CALIBRATION_FILE = Path(__file__).parent / "calibration.json"


def verdict(m):
    """Calibrated AI probability + label, or None if calibrate.py has not been run."""
    if not CALIBRATION_FILE.exists() or features(m) is None:
        return None
    c = json.loads(CALIBRATION_FILE.read_text())
    z = sum(w * (x - mu) / sd for w, x, mu, sd in zip(c["weights"], features(m), c["mean"], c["std"])) + c["bias"]
    p = 1 / (1 + math.exp(-z))
    short = m.get("token_count", 0) < MIN_DOC_TOKENS
    if short:
        label = "Inconclusive (too short)"
    elif p >= c["bands"]["likely_ai"]:
        label = "Likely AI-written"
    elif p <= c["bands"]["likely_human"]:
        label = "Likely human-written"
    else:
        label = "Inconclusive"
    return {"ai_probability": round(p, 3), "label": label, "held_out": c["held_out"], "dataset": c["dataset"]}


GLTR_COLORS = [(10, "#b7f0b1"), (100, "#fff3a3"), (1000, "#ffc0b3")]


def token_heatmap(text: str, tokens) -> str:
    """GLTR-style HTML: green top-10, yellow top-100, red top-1000, purple beyond."""
    parts, pos = [], 0
    for t in tokens:
        if t["start"] < pos:
            continue
        parts.append(html.escape(text[pos:t["start"]]))
        color = next((c for k, c in GLTR_COLORS if t["rank"] <= k), "#e0c3ff")
        parts.append(f'<span style="background:{color};color:#0B1022" title="rank {t["rank"]}">'
                     f'{html.escape(text[t["start"]:t["end"]])}</span>')
        pos = t["end"]
    parts.append(html.escape(text[pos:]))
    return "".join(parts).replace("\n", "<br>")


def predictable_runs(text, tokens, max_rank=3, min_len=6):
    """Spans of >= min_len consecutive tokens each in the model's top-`max_rank` predictions."""
    runs, cur = [], []
    for t in tokens + [{"rank": max_rank + 1}]:
        if t["rank"] <= max_rank:
            cur.append(t)
            continue
        if len(cur) >= min_len:
            runs.append(text[cur[0]["start"]:cur[-1]["end"]].strip())
        cur = []
    return runs


# (key, label, direction that looks machine-like, what it measures / source)
SIGNALS = [
    ("binoculars", "Binoculars", "lower",
     "Hans et al. 2024: perplexity / cross-perplexity of two related models. Paper threshold 0.9015 is for Falcon-7B only."),
    ("fast_detectgpt", "Fast-DetectGPT", "higher",
     "Bao et al. 2024: how far the text's log-likelihood sits above what the model would sample (z-like)."),
    ("perplexity", "Perplexity", "lower", "How surprised the observer model is. Formal and non-native writing also scores low."),
    ("gltr_top10", "GLTR top-10 share", "higher", "Gehrmann et al. 2019: share of tokens that were the model's top-10 guess."),
]

# Compact codes for the token-lean evidence block: (code, key, direction, short name)
CODES = [("B", "binoculars", "lower", "Binoculars"), ("F", "fast_detectgpt", "higher", "Fast-DetectGPT"),
         ("P", "perplexity", "lower", "perplexity"), ("G", "gltr_top10", "higher", "top-10 token share")]


def _codes(m):
    return " ".join(f"{c}={m[k]:.3g}" for c, k, _, _ in CODES if m.get(k) is not None)


def evidence_report(report) -> str:
    """Token-lean evidence: one line of codes per scored paragraph plus a priority rank (mean rank across signals).
    Paragraphs under MIN_TOKENS are listed as not scored, so greetings and sign-offs never get priority."""
    scored = [p for p in report["paragraphs"] if p.get("binoculars") is not None]
    ranks = {p["index"]: [] for p in scored}
    for _, k, d, _ in CODES:
        for r, p in enumerate(sorted((p for p in scored if p.get(k) is not None),
                                     key=lambda p: p[k], reverse=d == "higher"), 1):
            ranks[p["index"]].append(r)
    order = sorted(scored, key=lambda p: sum(ranks[p["index"]]) / max(len(ranks[p["index"]]), 1))
    priority = {p["index"]: i for i, p in enumerate(order, 1)}
    key = " ".join(f"{c}={name}({'↓' if d == 'lower' else '↑'}AI)" for c, _, d, name in CODES)
    lines = [f"key: {key}", f"DOC {_codes(report['document'])}"]
    if report["document"].get("warning"):
        lines.append("DOC note: " + report["document"]["warning"])
    for p in report["paragraphs"]:
        if p["index"] in priority:
            lines.append(f"P{p['index']} priority={priority[p['index']]}/{len(scored)} {_codes(p)}")
            if p.get("predictable_runs"):
                lines.append("predictable: " + " | ".join(f'"{r}"' for r in p["predictable_runs"]))
        else:
            lines.append(f"P{p['index']} not scored (too short): keep unless it reads wrong")
        lines.append(p["text"])
    return "\n".join(lines)


PROMPT_TEMPLATE = (Path(__file__).parent / "rewrite_prompt.md").read_text()


def rewrite_prompt(report) -> str:
    return PROMPT_TEMPLATE.replace("{{EVIDENCE}}", evidence_report(report))


CSV_FIELDS = ["index", "word_count", "token_count", "binoculars", "fast_detectgpt", "perplexity", "gltr_top10"]


def analyze_document(text, observer="Qwen/Qwen2.5-0.5B", performer="Qwen/Qwen2.5-0.5B-Instruct",
                     max_tokens=512) -> Dict[str, Any]:
    paragraphs = split_paragraphs(text)
    if not paragraphs:
        raise ValueError("No readable text found.")
    device = pick_device()
    tok, obs = load_causal(observer, device)
    perf = obs if not performer or performer == observer else load_causal(performer, device)[1]

    doc = "\n\n".join(paragraphs)
    tokens = score_tokens(doc, tok, obs, perf, max_tokens, device)

    results, pos = [], 0
    for i, para in enumerate(paragraphs, 1):
        s, e = pos, pos + len(para)
        pos = e + 2
        ptoks = [t for t in tokens if s <= t["start"] < e]
        item = {"index": i, "text": para, "word_count": len(para.split()), "token_count": len(ptoks)}
        if len(ptoks) >= MIN_TOKENS:
            item.update(summarize(ptoks))
            item["predictable_runs"] = predictable_runs(doc, ptoks)
            if len(ptoks) < 50:
                item["warning"] = "Short paragraph: scores are unstable below ~50 tokens."
        else:
            item["warning"] = f"Too short to score (under {MIN_TOKENS} tokens)."
        item["heatmap"] = token_heatmap(doc[s:e], [{**t, "start": t["start"] - s, "end": t["end"] - s}
                                                   for t in ptoks])
        results.append(item)

    document = {**summarize(tokens), "word_count": len(re.findall(r"\b\w+\b", doc)),
                "paragraph_count": len(paragraphs)}
    if len(tokens) < MIN_DOC_TOKENS:
        document["warning"] = (f"Only {len(tokens)} tokens. Below ~{MIN_DOC_TOKENS} tokens no detector is reliable, "
                               "so treat these scores as noise.")

    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(results)
    return {"observer": observer, "performer": performer if perf is not obs else None, "device": device,
            "document": document, "paragraphs": results, "csv": out.getvalue()}
