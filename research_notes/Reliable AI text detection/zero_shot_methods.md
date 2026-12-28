# Zero-shot / training-free AI-generated text detection (state as of Dec 2026)

Note on sourcing: about 20 tool calls. Numbers marked (abstract) or (README) come from the primary page of the paper or repo. Several 2026 papers were seen only as search-result titles or snippets, and are marked as such. "Older" means a result measured on 2023-2024 generators (GPT-3.5/GPT-4-era, Falcon/Llama-2 scorers).

## Q1. Methods, mechanisms and headline numbers

### Takeaway
The workhorses are still **Binoculars** (perplexity / cross-perplexity ratio, 2 LLM forward passes) and **Fast-DetectGPT** (analytic conditional probability curvature, 1-2 forward passes). 2025-2026 work mostly does one of three things:
- improves the statistic (Lastde++, AdaDetectGPT, SpecDetect, DNA-DetectLLM),
- aligns the surrogate scorer to the closed model that wrote the text (DALD, ImBD, Glimpse, kNNProxy),
- adds calibrated FPR control (conformal prediction).

Headline AUROCs of about 0.95-0.99 are measured on older generators with no attack. TPR at 1% FPR on modern generators is often only 0.5-0.8.

### Cited Findings

**Binoculars (Hans et al., arXiv 2401.12070, ICML 2024; older results)**
- Score: B(s) = log PPL_M1(s) / log X-PPL_M1,M2(s). This is the observer's perplexity divided by the cross-perplexity between observer and performer. The default pair is Falcon-7B (observer) and Falcon-7B-Instruct (performer), and the two models must share a tokenizer. — [arXiv HTML v3](https://arxiv.org/html/2401.12070v3)
- Headline: detects over 90% of ChatGPT samples at **0.01% FPR**, with no training data. — [arXiv abs](https://arxiv.org/abs/2401.12070)
- AUC and TPR@0.01% FPR, Falcon pair vs LLaMA pair (Table 4):

  | Dataset | Falcon AUC | Falcon TPR | LLaMA AUC | LLaMA TPR |
  |---|---|---|---|---|
  | Writing Prompts | 1.00 | 0.93 | 1.00 | 0.95 |
  | News | 1.00 | 0.95 | 1.00 | 0.99 |
  | Essay | 1.00 | 0.98 | 1.00 | 0.99 |

  Open Orca with the global threshold: 92% of GPT-3 and 89.57% of GPT-4 samples detected. — [arXiv HTML v3](https://arxiv.org/html/2401.12070v3)
- The ratio is what matters. Falcon perplexity alone on News has AUC 0.99 but only 0.65 TPR@0.01% FPR, and LLaMA X-PPL alone gets 0.00 TPR. — [arXiv HTML v3](https://arxiv.org/html/2401.12070v3)
- Frontier API text in the paper's own Table 8: 58.13% false-negative rate on GPT-4 and 3.10% on Gemini-1.0-pro. This shows sharp degradation on newer chat models. — [arXiv HTML v3](https://arxiv.org/html/2401.12070v3)
- Other limitations:
  - Poor recall on non-English text (Bulgarian and Urdu are especially weak).
  - Memorized text scores as machine (the US Constitution scored 0.76).
  - Adversarial evasion and models over 30B were not tested.
  - ESL essays: 99.67% accuracy both raw and grammar-corrected.
  - Stylistic prompts (e.g. "pirate") cost only about 1% sensitivity.
  — [arXiv HTML v3](https://arxiv.org/html/2401.12070v3)
- Repo: BSD-3-Clause, with one global threshold tuned on the Falcon-7B pair. It says it is for academic use and advises human supervision. — [GitHub ahans30/Binoculars](https://github.com/ahans30/Binoculars)

**Fast-DetectGPT (Bao et al., ICLR 2024)**
- Mechanism: "conditional probability curvature". It compares the log-likelihood of the observed tokens against the expected log-likelihood of tokens sampled from a sampling model, computed analytically. It takes about 1-2 forward passes instead of DetectGPT's roughly 100 perturbations. — [GitHub](https://github.com/baoguangsheng/fast-detect-gpt)
- README AUROC vs DetectGPT (older results):
  - White-box, 5 source models: 0.9887 vs 0.9554.
  - Black-box ChatGPT/GPT-4: 0.9338 vs 0.7225.
  - About 340x faster than DetectGPT on an A100.
  — [GitHub](https://github.com/baoguangsheng/fast-detect-gpt)
- **Update dated 31 Jan 2026:** the repo now recommends **Llama3-8B / Llama3-8B-Instruct** as the sampling/scoring pair. It reports they substantially beat falcon-7b and falcon-7b-instruct, especially on text from LRMs (reasoning models). The ranking given is Llama3 > Falcon-7B >> GPT-J-6B, GPT-Neo-2.7B. The repo is MIT licensed and has an API and demo at fastdetect.net. — [GitHub](https://github.com/baoguangsheng/fast-detect-gpt)

**Binoculars vs Fast-DetectGPT head-to-head (newer generators)**
- NAACL 2025 Findings, TPR@1% FPR:

  | Generator | Binoculars TPR (AUROC) | Fast-DetectGPT TPR (AUROC) |
  |---|---|---|
  | GPT-4o | 0.68 (0.936) | 0.52 (0.928) |
  | Llama-3 | 0.80 (0.970) | 0.67 (0.949) |

  The paper argues TPR at low FPR matters more than AUROC. — [ACL Anthology 2025.findings-naacl.271](https://aclanthology.org/2025.findings-naacl.271.pdf)
- Fast-DetectGPT TPR@1% FPR ranges from about 0.05 to 0.74 depending on the generator, while its AUROC stays high, so AUROC hides weak low-FPR behaviour. — [arXiv 2412.05139](https://arxiv.org/pdf/2412.05139)
- RealDet at 0.5% FPR: Binoculars 84.34% TPR vs Fast-DetectGPT 69.32%. The same paper adds multiscaled conformal prediction to bound FPR. — [arXiv 2505.05084](https://arxiv.org/pdf/2505.05084)

**DetectGPT (Mitchell et al., ICML 2023; older)**
- Mechanism: probability curvature. Machine text sits near a local maximum of log p, so T5 mask-fill perturbations lower its log-prob more than they lower human text's. Needs roughly 100 perturbations per text, so cost is very high.
- About 340x slower than Fast-DetectGPT. — [Fast-DetectGPT GitHub](https://github.com/baoguangsheng/fast-detect-gpt)
- DIPPER paraphrasing cut DetectGPT's accuracy at 1% FPR from 70.3% to a much lower figure (exact value truncated in the snippet). — [Krishna et al. arXiv 2303.13408](https://arxiv.org/html/2303.13408v2)

**Ghostbuster (Verma et al., NAACL 2024; older)**
- Not strictly zero-shot: a trained classifier sits on top. It passes text through weaker LMs, runs a structured search over feature combinations, and trains a classifier on the selected features. It does not need the target model's probabilities. — [arXiv 2305.15047](https://arxiv.org/abs/2305.15047)
- 99.0 F1 cross-domain. Generalization gains of +7.5 F1 across domains, +2.1 across prompting strategies and +4.4 across LMs (abstract). — [arXiv 2305.15047](https://arxiv.org/abs/2305.15047)
- The Binoculars paper reports Ghostbuster detects ChatGPT text but fails reliably on LLaMA text, and that Binoculars beats it out of domain. — [Binoculars HTML](https://arxiv.org/html/2401.12070v3)

**Raidar (Mao et al., ICLR 2024; rewrite-based)**
- Mechanism: ask an LLM to rewrite the text and measure the edit distance. LLMs change human text more than AI text. Uses only symbols, so it works with black-box LLMs. Improves the F1 of existing detectors by up to 29 points across news, creative writing, essays, code, Yelp and arXiv (abstract). — [arXiv 2401.12970](https://arxiv.org/abs/2401.12970)

**Glimpse (Bao et al., ICLR 2025)**
- Mechanism: estimates full next-token distributions from the top-k log-probs a proprietary API returns. It uses geometric/exponential decay, Zipfian or MLP estimators. This lets Entropy, Rank, Log-Rank and Fast-DetectGPT run with GPT-3.5 or similar as the scorer. — [arXiv 2412.11506](https://arxiv.org/abs/2412.11506v2), [ICLR 2025](https://iclr.cc/virtual/2025/poster/29149)
- Average AUROC about 0.95 over five recent source models, with GPT-3.5 scoring and Fast-DetectGPT as the detector. Reported values: ChatGPT 0.98, GPT-4 0.94, Claude-3 Sonnet 0.96, Claude-3 Opus 0.97, Gemini-1.5 Pro 0.92. Code: github.com/baoguangsheng/glimpse. — [arXiv 2412.11506](https://arxiv.org/pdf/2412.11506)

**Lastde / Lastde++ (ICLR 2025)**
- Mechanism: treats the token-probability sequence as a time series. It combines a local diversity-entropy statistic (human text fluctuates more sharply) with global log-likelihood. Lastde++ adds Fast-DetectGPT-style analytic sampling. — [OpenReview](https://openreview.net/forum?id=vo4AHjowKi), [GitHub](https://github.com/TrustMedia-zju/Lastde_Detector)
- README average AUROC:

  | Setting | Lastde | Lastde++ | Fast-DetectGPT |
  |---|---|---|---|
  | White-box, 12 models | 95.89 | 98.85 | 97.82 |
  | Black-box, GPT-J-6B scorer | 86.38 | 91.47 | 85.68 |
  | GPT-4-Turbo only | 81.33 | 88.45 (ExpStd) | 88.18 |

  Lastde++ (ExpStd) reaches 93.14 on GPT-4o and 99.97 on Claude-3-Haiku. Experiments ran on 2x RTX 3090. — [GitHub](https://github.com/TrustMedia-zju/Lastde_Detector)

**AdaDetectGPT (NeurIPS 2025)**
- Mechanism: learns a "witness function" from a small amount of training data and plugs it into logits-based statistics. Gives statistical guarantees on TPR, FPR, TNR and FNR. Improves on the state of the art by up to 37%, nearly uniformly across datasets and LLMs. — [arXiv 2510.01268](https://arxiv.org/abs/2510.01268)
- Black-box tests cover GPT-4o, Claude-3.5-Haiku and Gemini-2.5-Flash, with Gemma-2 sampling/scoring models (snippet). Code: github.com/Mamba413/AdaDetectGPT. — [arXiv PDF](https://arxiv.org/pdf/2510.01268)
- Only lightly "training-free": it needs a small fitted component.

**DALD (Zeng et al., NeurIPS 2024)**
- Mechanism: fine-tunes the surrogate scorer on fewer than 10K public outputs of ChatGPT, GPT-4 and Claude-3, so its distribution matches the closed target. Works as a plug-in for DetectGPT, DNA-GPT and Fast-DetectGPT. — [arXiv 2406.05232](https://arxiv.org/abs/2406.05232), [NeurIPS](https://neurips.cc/virtual/2024/poster/94084)
- Third-party aggregator, unverified: on "Modern RAID Claude", Calibrated DMAP has 96.1 AUROC, DALD 94.3 and Fast-DetectGPT 79.9. DALD leads "Modern RAID Gemini" at 95.7. — [SOTA2 Claude](https://www.sota2.com/research/sota/machine-generated-text-detection-on-modern-raid-claude), [SOTA2 Gemini](https://www.sota2.com/research/sota/machine-generated-text-detection-on-modern-raid-gemini)

**ImBD, Imitate Before Detect (AAAI 2025)**
- Mechanism: style-preference optimization (SPO) fine-tunes the scoring LLM toward machine style. It then applies a Fast-DetectGPT-style distribution comparison. Targets machine-*revised* (polished) text.
- Reports +13% AUC over the state of the art on text revised by open-source LLMs. Weights at HF xyzhu1225/ImBD-inference. — [arXiv 2412.10432](https://arxiv.org/abs/2412.10432v1), [project page](https://machine-text-detection.github.io/ImBD)

**Other 2025-2026 methods (seen in search results only, numbers not verified)**
- DNA-DetectLLM (mutation-repair) claims 97.23% AUROC even under DIPPER paraphrase. — [arXiv 2509.15550](https://arxiv.org/html/2509.15550v1)
- SpecDetect (spectral analysis of the token-probability sequence, training-free). — [arXiv 2508.11343](https://arxiv.org/pdf/2508.11343)
- kNNProxy (training-free proxy alignment for black-box detection). — [arXiv 2604.02008](https://arxiv.org/pdf/2604.02008)
- WaveDetect (wavelet transform) is listed at 99.44 AUROC on RAID 1.0 ChatGPT on the aggregator. — [arXiv 2606.23336](https://arxiv.org/pdf/2606.23336), [SOTA2](https://www.sota2.com/research/sota/machine-generated-text-detection-on-raid-1-0-test)
- Context Perturbation Discrepancy (Nov 2026). In its tables, Binoculars and Fast-DetectGPT do poorly on some sets at 5% FPR. — [arXiv 2611.32778](https://arxiv.org/pdf/2611.32778)
- Position-aware contrastive likelihood trajectories (Dec 2026). — [arXiv 2612.10386](https://arxiv.org/pdf/2612.10386)

**RAID benchmark (Dugan et al., ACL 2024)**
- Over 6M generations: 11 generators, 8 domains, 11 attacks, 4 decoding strategies. Detectors are "easily fooled". — [arXiv 2405.07940](https://arxiv.org/abs/2405.07940)
- Accuracy at 5% FPR, no attack: Originality 85.0, **Binoculars 79.6** (best open-source in the table), RADAR 70.9, GPTZero 66.5, GLTR 62.6. — [RAID HTML](https://arxiv.org/html/2405.07940)
- The official hidden test set is scored only through raid-bench.xyz, which I could not access. — [arXiv 2610.00883](https://arxiv.org/pdf/2610.00883)

### Inferences
- There is no single "algorithm that catches everything". The best open, training-free baselines are Binoculars and Fast-DetectGPT (with Llama3-8B per the 2026 README).
- Gains in 2025-2026 come mostly from **aligning the scorer to the generator** (DALD, ImBD, Glimpse, kNNProxy) or from **richer statistics on the token-probability sequence** (Lastde, SpecDetect, WaveDetect).
- For a local tool, Binoculars plus Fast-DetectGPT with a conformal or calibrated threshold is the defensible core. Lastde++ is a cheap add-on, since it reuses the same forward pass.

### Gaps
- No primary-source figures were fetched for DNA-GPT (Yang et al., ICLR 2024; truncate the text, regenerate the continuation and compare n-gram overlap) or DetectLLM LRR/NPR (Su et al., 2023). The search found no DIPPER numbers for them.
- The official RAID leaderboard (raid-bench.xyz) was not accessible. Aggregator numbers may mix splits and versions.
- Fast-DetectGPT's RAID attack numbers were not in the parsed RAID table.

## Q2. Degradation with smaller scoring models (0.5B-1.5B vs 7B)

### Takeaway
No rigorous, peer-reviewed controlled study of 0.5B/1.5B vs 7B scorers was found. The evidence is indirect: the official repos rank larger, newer scorers clearly higher, and small-scorer results are hobby-project level.

### Cited Findings
- Fast-DetectGPT's official ranking is Llama3-8B > Falcon-7B >> GPT-J-6B and GPT-Neo-2.7B. Llama3-8B beats Falcon-7B "substantially", especially on reasoning-model text (Jan 2026). — [GitHub](https://github.com/baoguangsheng/fast-detect-gpt)
- Binoculars scorer pairs vary widely. Several LLaMA-2 pairs reach about 98-99.7% TPR@0.01% FPR, while some pairs collapse to about 0.32%. Using identical Falcon-7B models for both roles is competitive but not optimal. — [Binoculars HTML](https://arxiv.org/html/2401.12070v3)
- Lastde's black-box AUROC with a GPT-J-6B scorer (86-91) sits well below its white-box AUROC (96-99), so scorer/generator mismatch costs about 5-10 AUROC points. — [Lastde GitHub](https://github.com/TrustMedia-zju/Lastde_Detector)
- Small-model reports (self-reported projects, low evidential weight):
  - A Fast-Detect-style project says Qwen2.5-0.5B at 256 tokens was "as accurate as" Qwen2.5-1.5B and ran at about 16 texts/s. — [GitHub gupta1705/AI-Text-Flagger](https://github.com/gupta1705/AI-Text-Flagger)
  - A Binoculars Qwen2.5-0.5B pair uses about 1.9 GB of weights. — [GitHub binoculars-local-mcp](https://github.com/gauravsdama/binoculars-local-mcp)
  - Moving to a 1.5B cross-model pair raised GPT-4 AUROC from 0.7919 to 0.8090. — [GitHub Hyuga18/ai-detector-paper](https://github.com/Hyuga18/ai-detector-paper)

### Inferences
- Expect noticeably weaker low-FPR performance from 0.5B scorers on modern frontier text. AUROC around 0.8 is plausible, versus 0.93-0.97 for 7-8B scorers. The thresholds published by the authors (tuned on Falcon-7B) do not transfer, so small scorers must be recalibrated on local human data.

### Gaps
- No controlled benchmark of Binoculars or Fast-DetectGPT across scorer sizes (Qwen2.5/Qwen3 0.5B, 1.5B, 3B, 7B) on 2025-2026 generators was found.

## Q3. Open-source implementations and recommended models

### Takeaway
Every major method has public Python/PyTorch code. The recommended scorers are 6-8B base/instruct pairs.

### Cited Findings
- Binoculars: github.com/ahans30/Binoculars, BSD-3, Falcon-7B + Falcon-7B-Instruct by default, one global threshold. — [GitHub](https://github.com/ahans30/Binoculars)
- Fast-DetectGPT: github.com/baoguangsheng/fast-detect-gpt, MIT, Llama3-8B(-Instruct) recommended since Jan 2026. The demo default is gpt-neo-2.7B, and GPT-J-6B is suggested as the sampling model. — [GitHub](https://github.com/baoguangsheng/fast-detect-gpt)
- Glimpse: github.com/baoguangsheng/glimpse, uses an API model's top-k logprobs. — [arXiv](https://arxiv.org/pdf/2412.11506)
- Lastde: github.com/TrustMedia-zju/Lastde_Detector. Examples use GPT-J-6B and Llama-3-8B, and the repo recommends ExpStd aggregation. — [GitHub](https://github.com/TrustMedia-zju/Lastde_Detector)
- AdaDetectGPT: github.com/Mamba413/AdaDetectGPT. — [arXiv](https://arxiv.org/abs/2510.01268)
- ImBD: Hugging Face xyzhu1225/ImBD-inference. — [HF](https://huggingface.co/xyzhu1225/ImBD-inference)
- DALD: code per the paper. — [arXiv 2406.05232](https://arxiv.org/abs/2406.05232)

### Inferences
- Binoculars and Fast-DetectGPT share the same building block (per-token log-probs and entropies from 1-2 causal LMs), so one implementation can compute both, plus the Lastde-style sequence features, from a single forward pass per model.

### Gaps
- Glimpse's README was not checked for which API models still expose logprobs in late 2026.

## Q4. Robustness: paraphrased, humanized, mixed and short texts

### Takeaway
Paraphrasing and synonym swapping are the main weakness, along with character tricks (homoglyphs) and attacks on *human* text that cause false positives. Reported robustness is overstated when only machine text is attacked. Short texts favour Binoculars, but no reliable numbers were found.

### Cited Findings
- RAID accuracy at 5% FPR for **Binoculars**:

  | Attack | Accuracy |
  |---|---|
  | None | 79.6 |
  | Paraphrase | 80.3 |
  | Synonym swap | 43.5 |
  | Misspelling | 78.0 |
  | Homoglyph | 37.7 |
  | Whitespace | 70.1 |
  | Delete articles | 74.3 |

  Originality drops to 9.3 on homoglyphs. A repetition penalty lowers every detector by up to 32 points, and random sampling is harder than greedy decoding. — [RAID HTML](https://arxiv.org/html/2405.07940)
- DIPPER paraphrase cut DetectGPT accuracy at 1% FPR from 70.3% to much lower. — [arXiv 2303.13408](https://arxiv.org/html/2303.13408v2)
- Two-sided evaluation (Oct 2026), covering 9 detectors:
  - Gains disappear when human text is also attacked (grammar correction, formatting, invisible characters). Attacked human text is misclassified at up to 100%.
  - Character attacks can be reversed by preprocessing. Word-level synonym substitution stays effective and cannot be reversed. — [arXiv 2610.18151](https://arxiv.org/abs/2610.18151)
  - Under DIPPER, AUROC rose for 5 of the 9 detectors, yet all of them caught fewer AI texts at a fixed cutoff. Binoculars: AUROC +0.081, but detection fell from 0.74 to 0.68 (snippet). — [arXiv PDF](https://arxiv.org/pdf/2610.18151)
- Proxy "humanizing" attacks, which fine-tune a small model to steer generation, make DNA-GPT the most fragile detector on Llama2-13B and Mixtral text. — [arXiv 2410.19230](https://arxiv.org/pdf/2410.19230)
- Machine-*revised* (polished human) text is hard enough that ImBD was built specifically for it (+13% AUC). — [arXiv 2412.10432](https://arxiv.org/abs/2412.10432v1)
- Short texts: Binoculars is stronger than Ghostbuster when there are few tokens (Fig. 2, no numbers given in the text). — [Binoculars HTML](https://arxiv.org/html/2401.12070v3)
- Memorized or famous human text gets flagged as machine. — [Binoculars HTML](https://arxiv.org/html/2401.12070v3)

### Inferences
- A practical pipeline needs several layers:
  - Unicode normalization (homoglyphs, invisible characters, whitespace) before scoring.
  - Abstaining or warning on texts under about 100-150 tokens.
  - Per-sentence or windowed scoring for mixed human/AI documents.
  - Reporting at a calibrated low-FPR threshold, not AUROC.
  - Treating synonym-swapped or "humanized" text as a known blind spot.
- None of these methods is reliable as sole evidence against an individual.

### Gaps
- No primary numbers were found for zero-shot detectors on mixed human/AI documents (segment-level boundary detection). Benchmarks for this exist but were not fetched.
- No numeric TPR-by-length curves (64, 128, 256 tokens) were extracted for Binoculars or Fast-DetectGPT.
- No results were found for commercial humanizer tools against these zero-shot methods specifically, beyond the RAID attacks and the 2026 two-sided paper.
