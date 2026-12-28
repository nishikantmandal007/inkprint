"""Revision loop: score every version of a draft, compare side by side, write a rewrite prompt for the latest.

    python loop.py draft_v0.txt                 # score + draft_v0.prompt.md
    python loop.py draft_v0.txt draft_v1.txt    # compare; prompt for v1
Accepts .txt, .pdf, .docx. Paste the .prompt.md into any LLM, save its revision as the next version, repeat.
"""
import argparse
import re
import sys
from pathlib import Path

from textforensics.analysis import SIGNALS, analyze_document, rewrite_prompt, verdict
from textforensics.extract import extract_text

KEYS = ["binoculars", "fast_detectgpt", "perplexity", "gltr_top10"]


def content_words(text):
    return {w for w in re.findall(r"[a-z]{4,}", text.lower())}


def retention(orig, new):
    """Share of the original's content words (4+ letters) still present — a crude meaning-drift check."""
    a = content_words(orig)
    return len(a & content_words(new)) / len(a) if a else 1.0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--observer", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--performer", default="Qwen/Qwen2.5-0.5B-Instruct")
    args = ap.parse_args(argv)

    texts = [extract_text(f.read_bytes(), f.name) for f in args.files]
    reports = [analyze_document(t, observer=args.observer, performer=args.performer or None) for t in texts]
    labels = {k: (lab, d) for k, lab, d, _ in SIGNALS}

    names = [f.stem for f in args.files]
    w = max(26, *(len(n) + 2 for n in names))
    print(f"\n{'signal':<20}{'machine-like':<14}" + "".join(f"{n:>{w}}" for n in names))
    rows = [(labels[k][0], labels[k][1], [r["document"].get(k) for r in reports]) for k in KEYS]
    vs = [verdict(r["document"]) for r in reports]
    rows.append(("AI probability", "higher", [v and v["ai_probability"] for v in vs]))
    rows.append(("Verdict", "-", [v["label"].replace("-written", "") if v else None for v in vs]))
    rows.append(("Words", "-", [r["document"]["word_count"] for r in reports]))
    rows.append(("Content kept", "-", [retention(texts[0], t) for t in texts]))
    for label, d, vals in rows:
        print(f"{label:<20}{d:<14}" + "".join(f"{_fmt(v):>{w}}" for v in vals))

    latest = reports[-1]
    for name, r in zip(names, reports):
        if r["document"].get("warning"):
            print(f"\n! {name}: {r['document']['warning']}")
    if len(reports) > 1:
        kept = retention(texts[0], texts[-1])
        if kept < 0.6:
            print(f"\n! Only {kept:.0%} of the original's content words remain: check the meaning was preserved.")
        print("\nParagraphs (latest), most machine-like first by Binoculars:")
        for p in sorted((p for p in latest["paragraphs"] if p.get("binoculars") is not None),
                        key=lambda p: p["binoculars"]):
            print(f"  #{p['index']:<3} binoculars {_fmt(p.get('binoculars')):>7}  "
                  f"fast-detectgpt {_fmt(p.get('fast_detectgpt')):>7}  {p['text'][:60]}…")

    out = args.files[-1].with_suffix(".prompt.md")
    out.write_text(rewrite_prompt(latest))
    print(f"\nPrompt for the next revision (paste into any LLM): {out}")


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 100 else f"{v:.1f}"
    return str(v)


if __name__ == "__main__":
    sys.exit(main())
