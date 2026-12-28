<p align="center">
  <img src="assets/logo.png" width="140" alt="Inkprint logo: a fingerprint drawn in green, yellow, coral and violet ridges">
</p>

<h1 align="center">Inkprint</h1>

<p align="center">
  <b>Find the fingerprint of machine-written text.</b><br>
  A private, local AI-text analyser built on published research: Binoculars, Fast-DetectGPT and GLTR.
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/screenshot-dark.png">
    <img src="assets/screenshot-light.png" width="820" alt="Inkprint in a Mac window showing a 'Likely AI-written' verdict at 93% AI probability with four signal cards">
  </picture>
</p>

<p align="center">
  <a href="#see-it-in-action">Demo</a> ·
  <a href="#install">Install</a> ·
  <a href="#the-math">The math</a> ·
  <a href="#measured-accuracy-held-out-raid-texts">Accuracy</a> ·
  <a href="#references">Papers</a>
</p>

## See it in action

<p align="center">
  <img src="assets/demo.gif" width="820" alt="Demo: the cursor clicks into the text box and types an abstract, clicks Analyse, a fingerprint animation scans, the camera zooms into the 93% Likely AI-written verdict and the four signals, opens the word heatmap, then switches to dark mode from the menu">
</p>

Paste text → click **Analyse** → a fingerprint scans while the models run → verdict, signals and a word-by-word heatmap → one-click switch to dark mode. ([Watch in 1080p with sound](assets/demo.mp4))

---

## Install

### One command (macOS)

```bash
curl -fsSL https://raw.githubusercontent.com/nishikantmandal007/inkprint/main/install.sh | bash
```

This takes about 5 minutes on first install. It will:

1. Download Inkprint to `~/Inkprint`
2. Install [uv](https://docs.astral.sh/uv/) if you don't have it
3. Create a Python 3.12 environment and install the dependencies
4. Download the two small reference models (about 2 GB, first time only)
5. Add **Inkprint.app** to `~/Applications`, so you can open it from Launchpad or Spotlight

Then open **Inkprint** like any other app. It opens in its own window, and closing the window shuts everything down. Nothing keeps running in the background.

### Step by step (macOS, Linux, Windows)

You need [git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/nishikantmandal007/inkprint.git
cd inkprint
./install.sh                 # macOS/Linux: sets everything up and builds the Mac app
```

Or by hand (any OS):

```bash
uv venv --python 3.12
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
python desktop.py                  # own window, stops when closed
# or: streamlit run app.py         # opens in your browser instead
```

### Update

Run the install command again. It pulls the latest version and rebuilds the app.

### Uninstall

```bash
rm -rf ~/Inkprint ~/Applications/Inkprint.app
rm -rf ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B*    # the downloaded models
```

## Use it

1. Paste text, or upload a **PDF, DOCX or TXT** file.
2. Click **Analyse**.
3. Read the verdict:

| Verdict | AI probability | Meaning |
|---|---|---|
| 🟩 **Likely human-written** | under 20% | Signals look like human writing |
| 🟨 **Inconclusive** | 20–80% | Not enough evidence either way. This is the most common result, and it's honest. |
| 🟥 **Likely AI-written** | over 80% | Several signals agree the text is machine-like |

Below the verdict:

- **Signal cards:** the four raw scores, each with a tooltip saying which direction looks AI-like.
- **Paragraph heatmap:** every word coloured by how predictable it was to the model (green = top-10 guess, through violet = rare). A wall of green reads as machine-like.
- **Rewrite prompt:** a compact, model-agnostic prompt plus evidence. Paste it into any AI model to revise your own draft, then paste the result back to re-check.
- **Export:** CSV and JSON reports.

Texts under about 150 tokens (roughly 100 words) always come back **Inconclusive (too short)**, because no detector is reliable that short.

### Compare drafts from the command line

```bash
.venv/bin/python loop.py draft_v1.txt draft_v2.txt
```

This prints every signal side by side, the AI probability and verdict for each draft, and how much of the original wording survived. It also writes `draft_v2.prompt.md` for the next revision.

## How it works

**Why does it download models?** Inkprint detects AI text by measuring how *predictable* each word is to a language model, the same kind of model that writes AI text. AI writing tends to pick the words a model expects; people surprise it more. The two small Qwen models (about 1 GB each, downloaded once to `~/.cache/huggingface`) are the measuring instruments. They only read your text and never generate or send anything. After the first download, Inkprint works fully offline.

**Light and dark mode:** Inkprint follows your system setting. To switch, open the **⋮ menu (top right)** and pick **Light**, **Dark** or **System**.

Everything runs **locally** (Apple-silicon GPU, CUDA or CPU). Your text never leaves your computer.

## The math

Inkprint tokenises your text into $x_1, \dots, x_n$ and runs it once through two related models: an **observer** $M_o$ (`Qwen2.5-0.5B`) and a **performer** $M_p$ (`Qwen2.5-0.5B-Instruct`). At each position $t$ each model gives a probability distribution over its whole vocabulary $V$ for the next token, $p_o(\cdot \mid x_{<t})$ and $p_p(\cdot \mid x_{<t})$. Every signal below is computed from those two distributions.

### 1. Perplexity

How surprised the observer is by the text. Machine text tends to be low-surprise.

$$\log \mathrm{PPL}(x) = -\frac{1}{n}\sum_{t=1}^{n} \log p_o(x_t \mid x_{<t})$$

### 2. GLTR top-10 share ([Gehrmann et al., 2019](https://arxiv.org/abs/1906.04043))

The rank of each actual token among the model's predictions, and the share that were top-10 guesses. This is also what colours the heatmap (top-10 green, top-100 yellow, top-1000 red, rarer violet).

$$r_t = 1 + \bigl|\{\, v \in V : p_o(v \mid x_{<t}) > p_o(x_t \mid x_{<t}) \,\}\bigr|, \qquad G = \frac{1}{n}\sum_{t=1}^{n} \mathbf{1}[r_t \le 10]$$

### 3. Binoculars ([Hans et al., ICML 2024](https://arxiv.org/abs/2401.12070))

Perplexity alone is fooled by text that is simply *about* predictable topics. Binoculars divides it by the **cross-perplexity**, which measures how surprising one model's predictions are to the other. That number captures how predictable this kind of text is *in general*. Low ratio → machine-like.

$$B(x) = \frac{-\frac{1}{n}\sum_{t} \log p_p(x_t \mid x_{<t})}{-\frac{1}{n}\sum_{t} \sum_{v \in V} p_o(v \mid x_{<t}) \, \log p_p(v \mid x_{<t})}$$

### 4. Fast-DetectGPT ([Bao et al., ICLR 2024](https://arxiv.org/abs/2310.05130))

Machine text sits near a *local peak* of model probability: the words actually chosen score higher than typical alternatives the model could have sampled. Fast-DetectGPT measures this **conditional probability curvature** analytically, in one pass, with no rewriting. It replaces the slow perturbation test of DetectGPT ([Mitchell et al., ICML 2023](https://arxiv.org/abs/2301.11305)). With $p_o$ as the sampling model and $p_p$ as the scoring model:

$$\mu_t = \sum_{v} p_o(v \mid x_{<t}) \log p_p(v \mid x_{<t}), \qquad \sigma_t^2 = \sum_{v} p_o(v \mid x_{<t}) \bigl(\log p_p(v \mid x_{<t})\bigr)^2 - \mu_t^2$$

$$D(x) = \frac{\sum_{t} \log p_p(x_t \mid x_{<t}) - \sum_{t} \mu_t}{\sqrt{\sum_{t} \sigma_t^2}}$$

$D$ behaves like a z-score: around 0 for human text, positive for machine text.

### 5. From signals to a verdict

The four signals are combined into one probability with a logistic regression. Fast-DetectGPT grows with $\sqrt{n}$, so it is divided by $\sqrt{n}$ to make it length-independent:

$$\mathbf{z} = \Bigl[\, B,\ \tfrac{D}{\sqrt{n}},\ \log \mathrm{PPL},\ G \,\Bigr], \qquad P(\text{AI} \mid x) = \sigma\!\left(\mathbf{w}^\top \frac{\mathbf{z} - \boldsymbol{\mu}}{\boldsymbol{s}} + b\right), \qquad \sigma(u) = \frac{1}{1 + e^{-u}}$$

$\mathbf{w}, b$ are fitted with L2-regularised gradient descent on human and chat-model texts from the **RAID** benchmark ([Dugan et al., ACL 2024](https://arxiv.org/abs/2405.07940)): GPT-4, ChatGPT, Llama, Mistral, Cohere and MPT across 8 domains. $\boldsymbol{\mu}, \boldsymbol{s}$ are the training means and standard deviations. The fitted values are in [`textforensics/calibration.json`](textforensics/calibration.json), and `python calibrate.py` refits them. Verdict bands: $P \ge 0.8$ Likely AI, $P \le 0.2$ Likely human, otherwise Inconclusive. Texts under 150 tokens are always Inconclusive.

The code for all of this is about 60 lines in [`textforensics/analysis.py`](textforensics/analysis.py) (`token_stats`, `summarize`, `verdict`), and [`test_analysis.py`](test_analysis.py) checks it against the formulas above.

### Measured accuracy (held-out RAID texts)

| | Result |
|---|---|
| Human texts wrongly labelled "Likely AI" | **0%** (0 of 65) |
| AI texts correctly labelled "Likely AI" | 46% |
| AI texts wrongly labelled "Likely human" | 3.5% |
| Paraphrased AI texts caught | 42% |
| Ranking quality (AUROC) | 0.93 |

Inkprint is tuned to avoid false accusations. When it says **Likely AI**, it is rarely wrong on this test set, but it misses many AI texts and says **Inconclusive** instead. The test set is small (122 texts), so 0 of 65 only rules out a false-positive rate above about 5%.

### Removed on purpose

A survey of the research is in [`reports/Reliable AI text detection.md`](reports/Reliable%20AI%20text%20detection.md). Based on it, Inkprint leaves out methods that are not reliable:

- **Unvalidated RoBERTa classifiers.** Generic RoBERTa detectors flagged 30–78% of human text as AI ([Jabarian & Imas, NBER WP 34223](https://www.nber.org/papers/w34223)).
- **Burstiness and sentence-length variation.** No peer-reviewed validation.
- **Heuristic DetectGPT/NPR perturbation tests, LRR and lexical diversity.** Either superseded by newer methods or descriptive only.
- **Watermark checks.** These need the AI provider's secret key, so no local tool can do them.

## Limitations

**No AI detector is reliable enough to decide on its own whether someone used AI.** That includes paid ones.

- Paraphrasing or light editing defeats every detector, Inkprint included ([Krishna et al., 2023](https://arxiv.org/abs/2303.13408); [Sadasivan et al., 2023](https://arxiv.org/abs/2303.11156)).
- Formal, templated or non-native writing can look machine-like ([Liang et al., 2023](https://arxiv.org/abs/2304.02819)).
- Accuracy drops on AI models, domains and writing styles the calibration has not seen.
- The default 0.5B models are small. Bigger pairs (Qwen2.5-1.5B, Llama-3-8B) detect better. Rerun `calibrate.py` after switching.
- Scanned PDFs are not OCR'd.

Use Inkprint to understand writing, to check your own drafts, or as one input to a conversation. **Never use it as the sole grounds for an academic, employment or disciplinary decision.**

## Project layout

```
app.py                     Streamlit interface
desktop.py                 Native-window launcher (stops the server on close)
install.sh                 One-command installer and Mac app builder
loop.py                    Compare drafts from the command line
calibrate.py               Fit the AI probability on RAID
textforensics/analysis.py  Signals, verdict, heatmap, rewrite evidence
textforensics/rewrite_prompt.md   Editable rewrite prompt template
textforensics/calibration.json    Fitted calibration and its held-out metrics
reports/                   Research survey behind the design
```

Run the tests with `uv pip install pytest && .venv/bin/python -m pytest -q`.

## References

1. Hans, A., Schwarzschild, A., Cherepanova, V., Kazemi, H., Saha, A., Goldblum, M., Geiping, J., & Goldstein, T. (2024). **Spotting LLMs With Binoculars: Zero-Shot Detection of Machine-Generated Text.** *ICML 2024.* [arXiv:2401.12070](https://arxiv.org/abs/2401.12070)
2. Bao, G., Zhao, Y., Teng, Z., Yang, L., & Zhang, Y. (2024). **Fast-DetectGPT: Efficient Zero-Shot Detection of Machine-Generated Text via Conditional Probability Curvature.** *ICLR 2024.* [arXiv:2310.05130](https://arxiv.org/abs/2310.05130)
3. Mitchell, E., Lee, Y., Khazatsky, A., Manning, C. D., & Finn, C. (2023). **DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature.** *ICML 2023.* [arXiv:2301.11305](https://arxiv.org/abs/2301.11305)
4. Gehrmann, S., Strobelt, H., & Rush, A. M. (2019). **GLTR: Statistical Detection and Visualization of Generated Text.** *ACL 2019 (System Demonstrations).* [arXiv:1906.04043](https://arxiv.org/abs/1906.04043)
5. Dugan, L., Hwang, A., Trhlik, F., Ludan, J. M., Zhu, A., Xu, H., Ippolito, D., & Callison-Burch, C. (2024). **RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors.** *ACL 2024.* [arXiv:2405.07940](https://arxiv.org/abs/2405.07940)
6. Sadasivan, V. S., Kumar, A., Balasubramanian, S., Wang, W., & Feizi, S. (2023). **Can AI-Generated Text be Reliably Detected?** [arXiv:2303.11156](https://arxiv.org/abs/2303.11156)
7. Chakraborty, S., Bedi, A. S., Zhu, S., An, B., Manocha, D., & Huang, F. (2023). **On the Possibilities of AI-Generated Text Detection.** [arXiv:2304.04736](https://arxiv.org/abs/2304.04736)
8. Krishna, K., Song, Y., Karpinska, M., Wieting, J., & Iyyer, M. (2023). **Paraphrasing evades detectors of AI-generated text, but retrieval is an effective defense.** *NeurIPS 2023.* [arXiv:2303.13408](https://arxiv.org/abs/2303.13408)
9. Liang, W., Yuksekgonul, M., Mao, Y., Wu, E., & Zou, J. (2023). **GPT detectors are biased against non-native English writers.** *Patterns.* [arXiv:2304.02819](https://arxiv.org/abs/2304.02819)
10. Jabarian, B., & Imas, A. (2025). **Artificial Writing and Automated Detection.** *NBER Working Paper 34223.* [nber.org/papers/w34223](https://www.nber.org/papers/w34223)
11. Qwen Team (2024). **Qwen2.5 Technical Report.** [arXiv:2412.15115](https://arxiv.org/abs/2412.15115)

A longer survey of the field, covering commercial tools, watermarking, benchmarks and theory, is in [`reports/Reliable AI text detection.md`](reports/Reliable%20AI%20text%20detection.md).
