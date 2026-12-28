import math

import torch

from textforensics.analysis import split_paragraphs, summarize, token_heatmap, token_stats


def test_metrics_match_reference_formulas():
    torch.manual_seed(0)
    T, V = 40, 50
    obs, perf, y = torch.randn(T, V), torch.randn(T, V), torch.randint(0, V, (T,))
    s = token_stats(obs, perf, y)
    toks = [{"start": i, "end": i + 1, **{k: v[i] for k, v in s.items()}} for i in range(T)]
    m = summarize(toks)

    lo, lp = obs.log_softmax(-1), perf.log_softmax(-1)
    # Binoculars (reference implementation): performer NLL / CE(observer probs, performer log-probs)
    nll = -lp.gather(-1, y[:, None]).mean()
    xent = -(lo.exp() * lp).sum(-1).mean()
    assert math.isclose(m["binoculars"], nll / xent, rel_tol=1e-3)
    # Fast-DetectGPT analytic: (sum log p - sum mu) / sqrt(sum var), sampling=observer, scoring=performer
    mu = (lo.exp() * lp).sum(-1)
    var = (lo.exp() * lp ** 2).sum(-1) - mu ** 2
    fd = (lp.gather(-1, y[:, None]).sum() - mu.sum()) / var.sum().sqrt()
    assert math.isclose(m["fast_detectgpt"], fd, rel_tol=1e-3)
    # Rank 1 == argmax
    assert all((r == 1) == (obs[i].argmax() == y[i]) for i, r in enumerate(s["rank"]))


def test_paragraphs_and_heatmap_escape():
    assert split_paragraphs("a\nb\n\n\nc") == ["a b", "c"]
    h = token_heatmap("<b>", [{"start": 0, "end": 3, "rank": 1}])
    assert "&lt;b&gt;" in h and "<b>" not in h


def test_predictable_runs_and_evidence():
    from textforensics.analysis import evidence_report, predictable_runs
    toks = [{"start": i, "end": i + 1, "rank": 1 if i < 7 else 50} for i in range(10)]
    assert predictable_runs("abcdefghij", toks) == ["abcdefg"]
    from textforensics.analysis import rewrite_prompt
    paras = [{"index": 1, "text": "x", "binoculars": 1.2}, {"index": 2, "text": "y", "binoculars": 0.8}]
    r = {"document": {}, "paragraphs": paras}
    e = evidence_report(r)
    assert "P1 priority=2/2 B=1.2" in e and "P2 priority=1/2 B=0.8" in e
    assert e in rewrite_prompt(r) and "{{EVIDENCE}}" not in rewrite_prompt(r)
    r["paragraphs"].append({"index": 3, "text": "Dear Sir,", "token_count": 3})
    e = evidence_report(r)
    assert "P3 not scored" in e and "priority=1/2" in e


def test_retention():
    from loop import retention
    assert retention("alpha beta gamma delta", "alpha beta") == 0.5
    assert retention("", "x") == 1.0


def test_verdict_bands(tmp_path, monkeypatch):
    import json
    from textforensics import analysis
    cal = {"weights": [-1, 0, 0, 0], "mean": [1, 0, 0, 0], "std": [0.1, 1, 1, 1], "bias": 0,
           "bands": {"likely_ai": 0.8, "likely_human": 0.2}, "held_out": {}, "dataset": "t"}
    f = tmp_path / "c.json"; f.write_text(json.dumps(cal))
    monkeypatch.setattr(analysis, "CALIBRATION_FILE", f)
    m = {"fast_detectgpt": 0, "perplexity": 1, "gltr_top10": 0.5, "token_count": 400}
    assert analysis.verdict({**m, "binoculars": 0.7})["label"] == "Likely AI-written"
    assert analysis.verdict({**m, "binoculars": 1.3})["label"] == "Likely human-written"
    assert analysis.verdict({**m, "binoculars": 1.0})["label"] == "Inconclusive"
    assert analysis.verdict({**m, "binoculars": 0.7, "token_count": 50})["label"] == "Inconclusive (too short)"
