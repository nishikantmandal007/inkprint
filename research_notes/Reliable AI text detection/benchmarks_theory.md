# Benchmarks for AI-Generated Text Detection and Theoretical Limits (as of Dec 2026)

## 1. What do the major benchmarks show (RAID, shared tasks, MAGE, DetectRL, M4/M4GT, 2025-2026 benchmarks)?

### Takeaway
On a fixed, known set of generators, domains and attacks, the best detectors score ~97-99% TPR at 5% FPR (RAID / COLING 2025 Task 3). Accuracy falls hard when the generator, domain, decoding settings or rewriting regime changes. Under shift, TPR at 1% FPR often drops from about 0.9 to between 0.03 and 0.3. Headline "99% accurate" claims only mean something for the test setting they were measured on.

### Cited Findings
**RAID (Dugan et al., ACL 2024; older, 2024)**
- Scale: 6M+ generations, 11 generators, 8 domains, 11 adversarial attacks, 4 decoding strategies. 12 detectors were evaluated (8 open, 4 closed). The authors conclude that detectors are "easily fooled" by attacks, sampling changes, repetition penalty and unseen models — [arXiv 2405.07940](https://arxiv.org/abs/2405.07940); [ACL Anthology](https://aclanthology.org/2024.acl-long.674)
- Accuracy at 5% FPR on non-adversarial text varies sharply with decoding. Binoculars: 99.9 (open chat, greedy) vs 86.6 (sampling + repetition penalty), and 0.6 on closed non-chat with sampling + repetition penalty. Originality: 98.6 → 86.3, and 51.2 on closed non-chat sampling. GPTZero: 98.8 → 93.7, but 9.4 / 4.8 on closed non-chat. Fast-DetectGPT: 98.6 → 74.5, and 0.6 on closed non-chat sampling — [RAID HTML Table 5](https://arxiv.org/html/2405.07940v2)
- A repetition penalty cuts accuracy by up to 32 points. Some detectors reach a 95%+ error rate when the generator, decoding or penalty changes — [RAID HTML](https://arxiv.org/html/2405.07940v2)
- Attack effects, accuracy at 5% FPR (baseline → attacked):
  - Originality: 85.0 → 9.3 with homoglyphs (−75.7), but +11.7 under paraphrase.
  - Binoculars: 79.6 → 37.7 with homoglyphs (−41.9) and → 43.5 with synonym swap (−36.1); paraphrase +0.7.
  - GLTR: −38.3 homoglyph, −31.4 synonym.
  - GPTZero was the most attack-stable: −0.3 to −5.5 across attacks.
  - RADAR: −1.4 to −11.6.
  - Source: [RAID HTML Table 6](https://arxiv.org/html/2405.07940v2)
- Some detectors could not reach low FPRs at all. ZeroGPT bottomed out at 16.9% FPR. FastDetectGPT reached 0.88% and Originality 0.62%. RAID does not report a full 1% FPR table — [RAID HTML](https://arxiv.org/html/2405.07940v2)
- The leaderboard is scored on a 10% unlabeled test split. Submissions go through the `raid-bench` package and a GitHub PR — [PyPI raid-bench](https://pypi.org/project/raid-bench/). The leaderboard URL (raid-bench.xyz/leaderboard) returned HTTP 404 when fetched in Dec 2026, so I could not get current rankings.

**COLING 2025 GenAI Detection Task 3 (cross-domain, run on RAID; Jan 2025)**
- 9 teams and 23 submissions — [arXiv 2501.08913](https://arxiv.org/html/2501.08913v1)
- Top TPR at 5% FPR:
  - No attacks: Leidos 99.4%, Pangram 99.3%.
  - With 11 attacks: Leidos and Pangram both 97.7%.
  - Mean across all submissions: 69.5% (no attacks) and 64.3% (attacks).
  - Source: [arXiv 2501.08913](https://arxiv.org/html/2501.08913v1)
- Hardest attacks (average TPR across submissions): homoglyph 49.2%, paraphrase 60.6%, synonym swap 61.3%. Zero-width space, upper/lower swap and whitespace insertion were mostly neutralized by preprocessing. Hardest domain was poetry (58.1%) — [arXiv 2501.08913](https://arxiv.org/html/2501.08913v1)
- The organizers warn that high scores reflect fixed, known models, domains and attacks and do not imply generalization. Confounding artifacts can inflate scores; for example, generated recipes had numbered steps and human recipes did not — [arXiv 2501.08913](https://arxiv.org/html/2501.08913v1)
- No 1% FPR results were reported.

**COLING 2025 Task 1 (English + multilingual binary detection; data from HC3, M4GT-Bench, MAGE)**
- 36 teams entered the monolingual track and 26 the multilingual track — [arXiv 2501.11012](https://arxiv.org/abs/2501.11012v2)
- The organizers' slides give a top English score of about 89.9%, and per-language highs for seen languages: Chinese 94.2, Russian 89.6, Spanish 89.5. These figures come from the slides, not the paper's tables — [Task 1 slides](https://genai-content-detection.gitlab.io/assets/presentations/GenAI_Content_Detection_Task_1.pdf)

**SemEval-2024 Task 8 (M4; boundary detection is covered in section 3)** — [overview arXiv 2404.14183](https://arxiv.org/html/2404.14183v1)

**DetectRL (NeurIPS 2024 D&B; older)**
- Adversarial perturbation attacks cut zero-shot detectors' AUROC by 39.28% on average. Supervised detectors were more robust across domains, generators and attacks — [arXiv 2410.23746](https://arxiv.org/html/2410.23746v1)
- A multilingual follow-up, DetectRL-X, appeared at ACL 2026. I did not find its numbers — [ACL 2026](https://aclanthology.org/2026.acl-long.1773.pdf)

**MAGE and cross-benchmark transfer ("Rethinking AI-Generated Text Detection", arXiv 2607.03680, Jul 2026)**
- A plain, fully fine-tuned RoBERTa matches or beats the specialized detectors that MAGE, IntelLabs, FAID and MIRAGE are built around. MAGE's long-context (Longformer) advantage shrinks against a 512-token baseline (AvgRec 89.2 vs 90.5) and reverses under paraphrase — [arXiv 2607.03680](https://arxiv.org/html/2607.03680)
- In-distribution (IntelLabs data), TPR at 0.1% FPR is about 99.9-100% for GPT-4o, Gemini-1.5 and Claude-3.5, and 95.4% for Llama-3.1 — [arXiv 2607.03680](https://arxiv.org/html/2607.03680)
- Cross-benchmark transfer, TPR at 1% FPR, collapses:
  - MAGE-trained: 0.801 in-distribution, 0.529 on IntelLabs, 0.038 on FAID, 0.242 on MIRAGE.
  - IntelLabs-trained: 0.034 on MAGE.
  - FAID-trained: 0.035 on MAGE.
  - Source: [arXiv 2607.03680](https://arxiv.org/html/2607.03680)
- Leave-one-domain-out within MAGE: TPR at 1% FPR is 0.588 (AUROC 0.934), improved to 0.690 with an ensemble. 60.4% of held-out human samples received p(machine) ≥ 0.95, so the detector confidently mislabels human text. "AUROC can hide this" — [arXiv 2607.03680](https://arxiv.org/html/2607.03680)
- Adding more source data does not close the shift gap — [arXiv 2607.03680](https://arxiv.org/html/2607.03680)

**ARB (matched authorship-rewriting benchmark, arXiv 2607.29539, Jul 2026)**
- Setup: 1,800 human texts and 23,400 texts in total. Four regimes: human, free LLM generation, LLM rewrite of human text (H2L), and LLM rewrite of LLM text (LLM2L). Generators were small open models (Llama-3.2-3B, Qwen2.5-7B, Mistral-7B, Gemma-2-9B) — [arXiv 2607.29539](https://arxiv.org/html/2607.29539v1)
- TPR at 1% FPR, free LLM generation → H2L:
  - Binoculars-falcon-7b: 0.935 → 0.151.
  - FastDetectGPT: 0.912 → 0.308.
  - RADAR: 0.668 → 0.122.
  - Supervised BERT/RoBERTa "Defense" models stayed near 0 (0.001-0.025) in every regime.
  - Source: [arXiv 2607.29539](https://arxiv.org/html/2607.29539v1)

**Other 2026 work**
- MELD (arXiv 2605.06903) reports 99.7% TPR at 1% FPR on a held-out pool from four frontier chat models. DeepSeek-V4-Flash and -Pro, which were unseen in training, got 98.0% and 98.3% TPR at 1% FPR. This is the authors' own claim from the abstract; I did not verify it independently — [arXiv 2605.06903](https://arxiv.org/html/2605.06903)
- StealthRL (arXiv 2602.08934) trains RL paraphrasers to evade several detectors at once — [arXiv 2602.08934](https://arxiv.org/pdf/2602.08934)
- MAGA-Bench (arXiv 2601.04633) targets "alignment-augmented" machine text — [arXiv 2601.04633](https://arxiv.org/pdf/2601.04633)
- BAID (arXiv 2512.11505) benchmarks bias in AI detectors — [arXiv 2512.11505](https://arxiv.org/pdf/2512.11505)

### Inferences
- The most realistic evaluations are the ones that hold out the generator, domain and rewriting regime, and that report TPR at ≤1% FPR. RAID's adversarial split, ARB's H2L regime and cross-benchmark transfer qualify. In-distribution leaderboard numbers of 99% are best-case figures.
- Character-level attacks (homoglyphs, zero-width characters) are cheap to neutralize with Unicode normalization. Semantic attacks (paraphrase, synonym swap, LLM rewriting) are the lasting problem.
- How a detector behaves under one attack does not predict how it behaves under another. Originality gains under paraphrase but collapses under homoglyphs.

### Gaps
- I could not retrieve the current RAID leaderboard (404 in Dec 2026).
- I did not get M4GT-Bench, MGTBench or TuringBench numbers this session. They are older (2020-2024) benchmarks.
- The COLING Task 1 per-system tables need the ACL Anthology PDF (2025.genaidetect-1.27).

## 2. Theory: can detection be reliable?

### Takeaway
The theory is not contested at the level of the math. Both camps agree detection power depends on the distance between the human and machine distributions and on how much text you see. They disagree about which regime is realistic. Single short texts from strong models, or paraphrased texts, are near the impossibility regime. Long texts, or many samples from one source, are detectable unless the distributions are identical.

### Cited Findings
- Sadasivan et al. (2023, revised Jan 2025):
  - A light paraphraser applied on top of an LLM breaks watermark, neural and zero-shot detectors.
  - Retrieval-based defenses fall to recursive paraphrasing.
  - As LMs approach human text, "even the best-possible detector may only perform marginally better than a random classifier."
  - The result extends to pseudorandom generators, up to a negligible term for polynomial-time detectors.
  - Watermarks can be spoofed so that human text gets flagged as AI.
  - Source: [arXiv 2303.11156](https://arxiv.org/abs/2303.11156v2)
  - The bound is AUROC ≤ 1/2 + TV(M,H) − TV(M,H)²/2. This is stated in the paper ([PDF](https://arxiv.org/pdf/2303.11156v2.pdf)), but my fetch only returned the abstract, so the exact form is from my prior knowledge and was not re-checked.
- Chakraborty et al. (2023): the impossibility result is too conservative because it ignores sample count. Detection is possible "unless the distributions of human and machine generated texts are exactly the same over the entire support." TV between n-fold product distributions tends to 1 exponentially in n. The required sample size grows as machine text becomes more human-like, and detectability improves with sequence length — [arXiv 2304.04736](https://arxiv.org/html/2304.04736v3)
- A survey of the debate frames TV as the maximum probability difference any event receives under the two distributions — [arXiv 2310.15264](https://arxiv.org/pdf/2310.15264)
- "Uncertainty in Authorship" (2025 preprint) uses information-theoretic bounds to argue that detector performance degrades to chance as the machine distribution approaches the human one. Its peer-review status is unknown — [arXiv 2509.11915](https://arxiv.org/html/2509.11915v1)
- Coding-theoretic limits on robust watermarking (2025) — [arXiv 2509.10577](https://arxiv.org/html/2509.10577v2)

### Inferences
- In practice, the "possibility" result needs either long documents or many i.i.d. samples from the same writer and model. Paraphrasing or human editing breaks the i.i.d. assumption because it moves the text toward the human distribution. That shrinks TV and raises the sample count needed.
- Instruction-tuned, RLHF'd models have a recognizable house style, so TV is not near 0 today. That empirical gap is what current detectors exploit, and the theory does not guarantee it will persist.

### Gaps
- I found no 2025-2026 consensus or survey paper that settles the debate.
- I did not locate "Varshney et al." in this session.

## 3. Does detection get harder with frontier models (GPT-5-class, Claude 4/5, Gemini 2.5/3)?

### Takeaway
The evidence is mixed and mostly not peer-reviewed. Detectors trained on older or other generators lose a lot of recall on new frontier models. Retraining on stronger generators and calibrating thresholds recovers much of it. Some vendors and authors claim near-perfect detection on frontier models.

### Cited Findings
- "To Catch a Frontier Model" (GitHub project, 2026, not peer-reviewed):
  - Fine-tuned Qwen3 detectors (1.7B-32B) near-perfect on their training generators had only 56.7% recall on Claude Opus 5.5 (macro-F1 0.766, AUROC 0.975).
  - Fast-DetectGPT had AUROC 0.25 on Claude.
  - Training on Kimi K2.6 text ×4 raised Claude recall to 92.3% (F1 0.961).
  - For "GPT-6.2 Sol", recall was 9.8% (baseline) and 28.7% (Kimi-trained) at the default threshold. The project says Sol "uses fewer stereotyped AI words than the human writers."
  - Bigger detectors did not help (1.7B 0.766 vs 32B 0.801 F1).
  - Results varied a lot across seeds (F1 0.62-0.88).
  - Source: [GitHub](https://github.com/jimmy19981226/frontier-ai-text-detection)
- A study of 300 articles generated with GPT-4o, o1 and Claude found that a majority vote of 5 frequent LLM users misclassified only 1 of 300, beating most commercial and open-source detectors, including under paraphrase and humanization — [arXiv 2501.15654](https://arxiv.org/abs/2501.15654). A search summary says the paper found that a top RAID detector could not correctly classify any AI articles at 5% FPR. I did not verify this in the full text.
- In-distribution, GPT-4o, Gemini-1.5 and Claude-3.5 are detected at ~100% TPR at 0.1% FPR. The difficulty is shift, not capability as such — [arXiv 2607.03680](https://arxiv.org/html/2607.03680)
- MELD claims 98-99.7% TPR at 1% FPR on frontier and unseen DeepSeek-V4 models (author claim) — [arXiv 2605.06903](https://arxiv.org/html/2605.06903)
- A claim that GPTZero's real-world FPR is about 18% vs the advertised 0.24% comes only from a blog citing third-party testing. It is unverified — [DEV Community](https://dev.to/tahazemmouri/are-ai-content-detectors-accurate-2026-benchmarks-false-positives-gij)

### Inferences
- Detection difficulty follows how far the generator is from the detector's training data, and how much each model's style deliberately avoids "AI-isms". It does not track raw capability. Detectors need constant retraining on new models, and any fixed detector decays.

### Gaps
- I found no peer-reviewed, independent benchmark that tests GPT-5, Claude 4.x/5.x and Gemini 2.5/3 at fixed low FPR.

## 4. Mixed / co-written text and boundary detection

### Takeaway
Segment-level detection is much less mature than whole-document detection. The best boundary error on SemEval-2024 was about 16 words MAE. Human text rewritten by an LLM (the common "co-written" case) is the hardest regime for document classifiers.

### Cited Findings
- SemEval-2024 Task 8 Subtask C, human→machine boundary scored by word-level MAE: 30 teams. Best MAE was 15.68 (TM-TREK), then 15.94 (AIpom), with others around 21.5-22.4 — [overview arXiv 2404.14183](https://arxiv.org/html/2404.14183v1); [AIpom](https://arxiv.org/pdf/2403.19354) (AIpom counts 33 teams, which conflicts with the overview); [TM-TREK](https://arxiv.org/html/2404.00899v1)
- Human text rewritten by an LLM (ARB H2L) drops TPR at 1% FPR to 0.15-0.31 for the best zero-shot detectors — [arXiv 2607.29539](https://arxiv.org/html/2607.29539v1)
- A 2026 benchmark targets progressive human-to-AI transformation at multiple granularities — [arXiv 2606.06481](https://arxiv.org/pdf/2606.06481)

### Gaps
- I found no numbers for multi-boundary or interleaved co-writing in 2025-2026.

## 5. Recommended evaluation practices

### Takeaway
Report TPR at fixed low FPR (1% and 0.1%) rather than accuracy or AUROC. Test on held-out generators, domains, decoding settings and attacks. Check calibration on human text from unseen domains, normalize Unicode first, and report variance across seeds.

### Cited Findings
- RAID and COLING Task 3 use TPR at 5% FPR as the main metric. RAID shows that some commercial detectors cannot reach low FPR at all (ZeroGPT minimum 16.9%) — [RAID](https://arxiv.org/html/2405.07940v2); [Task 3](https://arxiv.org/html/2501.08913v1)
- 2026 work uses TPR at 1% and 0.1% FPR and shows that AUROC hides failure under shift (AUROC 0.934 alongside TPR at 1% FPR of 0.588) — [arXiv 2607.03680](https://arxiv.org/html/2607.03680); ARB uses TPR at 1% FPR as its primary metric — [arXiv 2607.29539](https://arxiv.org/html/2607.29539v1)
- Common preprocessing, more variety in prompts and paraphrasers, more human data, and auditing for dataset artifacts — [Task 3](https://arxiv.org/html/2501.08913v1)
- Single runs are unreliable (F1 0.62-0.88 across seeds). Choose thresholds on validation-only human data at 1% FPR — [GitHub frontier project](https://github.com/jimmy19981226/frontier-ai-text-detection)
- Detectability rises with text length — [arXiv 2304.04736](https://arxiv.org/html/2304.04736v3)

### Gaps
- I found no standard protocol for length-stratified reporting or for calibrating probabilities across domains.
