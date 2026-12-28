import json
from pathlib import Path

import pandas as pd
import streamlit as st

from textforensics.analysis import SIGNALS, analyze_document, rewrite_prompt, verdict
from textforensics.extract import extract_text

LOGO = str(Path(__file__).parent / "assets" / "logo-256.png")
VERDICT_STYLE = {  # label -> (badge colour, icon)
    "Likely AI-written": ("red", ":material/smart_toy:"),
    "Likely human-written": ("green", ":material/person:"),
}

RIDGE_COLORS = ["#86EFAC", "#86EFAC", "#FDE68A", "#FDE68A", "#FCA5A5", "#FCA5A5", "#D8B4FE"]
RIDGES = "".join(
    f'<ellipse class="r" pathLength="100" rx="{(6 + i * 7.5) * 0.8:.1f}" ry="{6 + i * 7.5:.1f}" '
    f'stroke="{c}" transform="rotate({i * 47})" style="animation-delay:{i * 0.15:.2f}s"/>'
    for i, c in enumerate(RIDGE_COLORS))
# Shown while the models run: ridges draw themselves while a scan line sweeps the print. A self-contained
# SVG (CSS inside), shown with st.image because st.html strips SVG.
FINGERPRINT_LOADER = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="-66 -66 132 132" width="264" height="264">
<style>
.r{{fill:none;stroke-width:5;stroke-linecap:round;stroke-dasharray:64 36;animation:d 2.4s ease-in-out infinite}}
@keyframes d{{0%{{stroke-dashoffset:100;opacity:.35}}50%{{opacity:1}}100%{{stroke-dashoffset:0;opacity:.35}}}}
.s{{animation:s 1.4s ease-in-out infinite alternate}}
@keyframes s{{from{{transform:translateY(-60px)}}to{{transform:translateY(60px)}}}}
@media (prefers-reduced-motion:reduce){{.r,.s{{animation:none}}}}
</style>{RIDGES}
<rect class="s" x="-62" y="-1.5" width="124" height="3" rx="1.5" fill="#5B61E8" opacity=".9"/></svg>"""

st.set_page_config(page_title="Inkprint", page_icon=LOGO, layout="centered")
st.logo(LOGO, size="large")

with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
    st.image(LOGO, width=72, alt="")
    with st.container(gap="xsmall"):
        st.title("Inkprint")
        st.caption("Find the fingerprint of machine-written text. Runs entirely on your computer.")

with st.sidebar:
    st.header("Models", icon=":material/tune:")
    observer = st.text_input("Observer model", "Qwen/Qwen2.5-0.5B")
    performer = st.text_input("Performer model (same tokenizer)", "Qwen/Qwen2.5-0.5B-Instruct")
    max_tokens = st.slider("Window size (tokens)", 128, 1024, 512, 64)
    st.caption("Bigger pairs (Qwen2.5-1.5B / -Instruct, Llama-3-8B / -Instruct) detect better but need more RAM. "
               "The verdict is calibrated for the default pair; rerun `calibrate.py` after changing models.")
    st.caption(":material/contrast: Light or dark mode: ⋮ menu (top right) → Light, Dark or System.")

with st.container(border=True):
    pasted = st.text_area("Text to analyse", height=220, placeholder="Paste an essay, email or article…")
    upload = st.file_uploader("Or upload a document", type=["pdf", "docx", "txt"])

    source_text = pasted.strip()
    if upload is not None:
        try:
            source_text = extract_text(upload.getvalue(), upload.name)
        except Exception as exc:
            st.error(f"Could not read this file: {exc}")
            source_text = ""

    clicked = st.button("Analyse", type="primary", icon=":material/fingerprint:", width="stretch",
                        disabled=len(source_text) < 80)
    if len(source_text) < 80:
        st.caption("Add at least a few sentences to analyse.")

if clicked:
    loader = st.empty()
    with loader.container(horizontal_alignment="center", gap="small"):
        st.image(FINGERPRINT_LOADER, width=132, alt="Animated fingerprint: analysing your text")
        st.caption("Reading the ink…", text_alignment="center")
    try:
        st.session_state["report"] = analyze_document(
            source_text, observer=observer, performer=performer.strip() or None, max_tokens=max_tokens)
    except Exception as exc:
        st.exception(exc)
    finally:
        loader.empty()


def signal_table(m):
    rows = [{"Signal": label, "Value": m[k], "AI-like if": d, "What it measures": note}
            for k, label, d, note in SIGNALS if m.get(k) is not None]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


report = st.session_state.get("report")
if report:
    doc, paras = report["document"], report["paragraphs"]

    v = verdict(doc)
    with st.container(border=True):
        if v:
            color, icon = VERDICT_STYLE.get(v["label"], ("orange", ":material/help:"))
            st.badge(v["label"], color=color, icon=icon)
            st.metric("AI probability", f"{v['ai_probability']:.0%}")
            st.progress(v["ai_probability"])
            st.caption("Under 20%: likely human. 20–80%: inconclusive. Over 80%: likely AI.")
            m = v["held_out"]
            st.caption(f"Tested on {m['n_test_human'] + m['n_test_ai']} held-out RAID texts: "
                       f"{m['ai_flagged_likely_ai']:.0%} of AI texts labelled AI, "
                       f"{m['human_flagged_likely_ai']:.0%} of human texts wrongly labelled AI, "
                       f"{m['paraphrased_ai_flagged_likely_ai']:.0%} of paraphrased AI caught.")
        else:
            st.info("Run `python calibrate.py` once to turn the scores into a verdict.", icon=":material/info:")
        if doc.get("warning"):
            st.warning(doc["warning"], icon=":material/warning:")

    with st.container(horizontal=True):
        st.metric("Binoculars", doc.get("binoculars"), help="Lower = more AI-like", border=True)
        st.metric("Fast-DetectGPT", doc.get("fast_detectgpt"), help="Higher = more AI-like", border=True)
        st.metric("Perplexity", doc.get("perplexity"), help="Lower = more AI-like", border=True)
        st.metric("GLTR top-10", doc.get("gltr_top10"), help="Higher = more AI-like", border=True)
    st.caption(f"{doc['word_count']:,} words · {doc['paragraph_count']} paragraph{'s' if doc['paragraph_count'] != 1 else ''} · "
               f"{doc.get('token_count', 0):,} tokens · {report['device'].upper()}")

    with st.expander("Paragraph heatmap", icon=":material/grid_view:"):
        st.markdown(":green-badge[top-10] :orange-badge[top-100] :red-badge[top-1000] :violet-badge[rarer] "
                    "Each word is coloured by how easily the model predicted it. Mostly green reads as predictable.")
        for p in paras:
            st.markdown(f"**P{p['index']}** · Binoculars {p.get('binoculars') or '—'} · "
                        f"Fast-DetectGPT {p.get('fast_detectgpt') or '—'}")
            st.markdown(f"<div style='line-height:1.9'>{p['heatmap']}</div>", unsafe_allow_html=True)
            if p.get("warning"):
                st.caption(p["warning"])

    with st.expander("All signals", icon=":material/query_stats:"):
        signal_table(doc)

    with st.expander("Rewrite prompt for any AI model", icon=":material/edit_note:"):
        st.caption("The prompt plus compact evidence. Paste the model's answer back here to re-check it.")
        prompt = rewrite_prompt(report)
        st.download_button("Download prompt", prompt, file_name="inkprint_prompt.md", mime="text/markdown",
                           icon=":material/download:", width="stretch")
        st.code(prompt, language="markdown", wrap_lines=True)

    with st.expander("Export data", icon=":material/download:"):
        st.download_button("Metrics (CSV)", report["csv"], file_name="inkprint_metrics.csv", mime="text/csv")
        slim = {**report, "paragraphs": [{k: v for k, v in p.items() if k != "heatmap"} for p in paras]}
        st.download_button("Full report (JSON)", json.dumps(slim, indent=2), file_name="inkprint_report.json",
                           mime="application/json")

st.caption("No detector is reliable on its own. Formal, edited or non-native writing can look AI-like, and light "
           "paraphrasing defeats every detector. Never use Inkprint as the sole grounds for an academic or "
           "employment decision.")
