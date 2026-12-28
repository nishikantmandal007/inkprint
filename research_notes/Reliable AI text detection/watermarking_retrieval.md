# Watermarking and Retrieval-Based Detection of AI-Generated Text (state as of late Dec 2026)

## Q1. Academic schemes: Kirchenbauer green-list, reliability under paraphrase, Aaronson/Gumbel, Unigram, Christ et al. undetectable watermarks, impossibility results

### Takeaway
Keyed statistical watermarks are reliable on unedited, long text. They get steadily weaker as text is edited, paraphrased or translated. Theory says no watermark can survive a determined attacker who keeps quality (Zhang et al.), and practice shows spoofing is cheap. They are a provenance signal for cooperative cases. They are not proof against adversaries.

### Cited Findings
- (2023, older result) "On the Reliability of Watermarks for LLMs" (Kirchenbauer et al.) says watermarks stay detectable after human and machine paraphrasing, because paraphrases leak n-grams of the original. After strong human paraphrasing, detection at FPR 1e-5 needs about **800 tokens on average**. — [arXiv 2306.04634](https://arxiv.org/abs/2306.04634)
- (2023) Unigram-Watermark (Zhao et al.) uses a fixed green/red grouping. It claims provable robustness to editing and paraphrasing, plus guaranteed quality and detection. The abstract gives no numeric bound. — [arXiv 2306.17439](https://arxiv.org/abs/2306.17439)
- (2023) Christ, Gunn & Zamir build "undetectable" watermarks from one-way functions. Without the key, telling watermarked output from unwatermarked output is computationally intractable, even under adaptive querying. The abstract does not claim robustness to editing. — [arXiv 2306.09194](https://arxiv.org/abs/2306.09194)
- The Aaronson (2022) proposal is the root of the family. Anthropic says its Claude watermark (a SynthID-Text variant) "belongs to a family of methods traced to a 2022 proposal by Scott Aaronson." — [Anthropic](https://www.anthropic.com/news/claude-text-watermark)
- (ICML 2024) "Watermarks in the Sand" (Zhang et al.) proves that strong watermarking is impossible under natural assumptions. The assumptions are a quality oracle plus a perturbation oracle, giving a random walk over high-quality outputs. The proof holds even with a secret detection key. The authors' generic attack removed the watermarks of Kirchenbauer, Kuditipudi and Zhao (Unigram) "with only minor quality degradation." — [arXiv 2311.04378](https://arxiv.org/abs/2311.04378)
- (2023) DIPPER paraphrasing evades watermarking, GPTZero, DetectGPT and the OpenAI classifier. For example, DetectGPT fell from 70.3% to 4.6% detection at 1% FPR. — [Krishna et al., arXiv 2303.13408](https://arxiv.org/abs/2303.13408)

### Inferences
- The robustness claims (Unigram, Reliability paper) and the impossibility result do not contradict each other. Light or moderate edits leave enough signal on long text. A deliberate, quality-preserving rewrite (for example by another LLM) removes it.
- The required length grows sharply with how much the text was edited. A few hundred tokens of unedited text is enough. Heavily paraphrased text needs about 800 or more.

### Gaps
- I did not fetch the Aaronson/OpenAI Gumbel-max scheme's primary writeup or the Kuditipudi distortion-free paper this session, so no numbers are given for them.
- I did not extract Unigram's edit-distance bound.

## Q2. Google SynthID-Text: deployment, open source, accuracy, robustness

### Takeaway
SynthID-Text is deployed in Gemini, and since Transformers v4.46 anyone can use it to watermark their own models. The detector needs the secret keys, so the public cannot verify Gemini text locally. Independent tests show it holds up against synonym swaps and degrades under paraphrase and back-translation.

### Cited Findings
- Dathathri et al., "Scalable watermarking for identifying large language model outputs," Nature 634, 818–823 (Oct 2024). A live test across about **20 million Gemini responses** found no significant difference in user thumbs-up/down between watermarked and unwatermarked output. — [Crossref/Nature DOI](https://api.crossref.org/works/10.1038%2FS41586-024-08025-4); [IEEE Spectrum](https://spectrum.ieee.org/watermark-2669419608)
- The paper's authors acknowledge it is "still easy to alter a Gemini-generated text and fool the detector." — [IEEE Spectrum](https://spectrum.ieee.org/watermark-2669419608)
- Open-sourced: SynthID Text shipped in **Hugging Face Transformers v4.46.0** as a logits processor (`watermarking_config`). The config is `keys` (about 20–30 random integers) plus `ngram_len` (default 5). Detection uses a `BayesianDetectorModel` that must be **trained per watermark configuration**, with about 10k or more examples recommended. The configuration must be kept private, "or others may be able to replicate the watermark." HF says it survives cropping, changing a few words and mild paraphrasing, and that confidence "can drop substantially" under heavy rewrite or translation. It is weaker on factual responses. — [Hugging Face blog](https://huggingface.co/blog/synthid-text)
- Independent robustness test (Han et al., Aug 2025; Sheared-LLaMA-1.3B, 200-token samples, C4). The baseline was TPR 1.0 / FPR 0.0. — [arXiv 2508.20228v2](https://arxiv.org/html/2508.20228v2)
  - Synonym substitution at 30% / 50% / 70%: TPR 0.98 / 0.91 / 0.82; F1 0.987 / 0.936 / 0.884
  - DIPPER paraphrase: TPR about 0.90–0.92, but FPR 0.125–0.23; F1 0.84–0.90
  - Copy-paste dilution at 10x: FPR 0.53, F1 0.788
  - Back-translation via Chinese: TPR 0.675, FPR 0.225, F1 0.711
  - Note: the paper's baseline tables are internally inconsistent (one lists FPR 0.005).
- A March 2026 theoretical analysis designs a "layer inflation attack" that breaks SynthID-Text. A May 2026 paper reports vulnerability to aggressive paraphrasing and token shuffling. — [arXiv 2603.03410](https://arxiv.org/abs/2603.03410); [arXiv 2605.07481](https://arxiv.org/pdf/2605.07481) (search-snippet level only; not fetched)
- Google's SynthID Detector portal (May 2025, waitlist) and in-Gemini verification (Nov 2025) check images, video and audio. The Gemini app allows about 10 image, 10 video and 10 audio checks per 24 hours. The pages found describe media checks, not Gemini text. A negative result does not rule out other AI. — [Google blog: SynthID Detector](https://blog.google/technology/ai/google-synthid-ai-content-detector/); [Gemini Help](https://support.google.com/gemini/answer/16722517)

### Inferences
- Paraphrase hurts SynthID more by raising false positives (FPR up to 0.23) than by lowering TPR. In a forensic setting, that makes its outputs on edited text hard to trust either way.

### Gaps
- I did not confirm whether the SynthID Detector portal now accepts text, or who has access to it as of Dec 2026.
- I could not access the Nature paper's own detection-accuracy tables this session.

## Q3. Provider deployment by late 2026 and regulation (EU AI Act Art. 50, China, California, C2PA for text)

### Takeaway
2026 is the turning point. The EU AI Act Art. 50 transparency obligations have applied since **2 Aug 2026**, and the Code of Practice was finalised 10 June 2026. Since then Google (SynthID), Anthropic (global, Aug 2026) and OpenAI (EU-only ChatGPT/Codex, Oct–Dec 2026) all watermark text with keyed token-sampling schemes. Every one keeps its detector **private or gated**. C2PA is used for images and files, not plain text.

### Cited Findings
**EU**
- Art. 50 transparency obligations apply from **2 Aug 2026**. Providers must make outputs, text included, machine-readable and detectable as AI-generated. — [EC Code of Practice page](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content)
- The final Code of Practice on Transparency of AI-Generated Content was published on **10 June 2026**, and about **190 organisations** had signed by end of July 2026. Section 1 covers provider marking and detection; Section 2 covers deployer labelling. Labelling of public-interest text is exempt if a human reviewed it and took editorial responsibility. — [EC](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content)
- According to the Bundesnetzagentur summary, AI-generated content must carry an imperceptible watermark that is hard to separate from the content, except **very short text**. — [Bundesnetzagentur](https://bundesnetzagentur.de/EN/Areas/Digitalisation/AI/04_Transparency/code_of_practice/start.html)
- Systems placed on the market before 2 Aug 2026 have until **2 Dec 2026** to comply with Art. 50(2). — [ML6](https://www.ml6.eu/en/blog/ai-act-article-50-marking-deadline) (secondary)
- Anthropic, Google, Meta, Microsoft and OpenAI have committed to the EU code. — [TechCrunch](https://techcrunch.com/2026/10/05/openai-will-start-watermarking-chatgpts-text-in-the-eu/)

**Google**
- SynthID-Text runs in Gemini production, as reported in the Nature paper and by Google. — [IEEE Spectrum](https://spectrum.ieee.org/watermark-2669419608); [InfoQ](https://infoq.com/news/2026/08/eu-ai-content-watermark)

**Anthropic** (primary source)
- Announced **14 Aug 2026** and updated 1 Sep 2026 with detection API information. Models launched from 2 Aug 2026 watermark text **globally**. Older models will be "rolled out over the coming months." — [Anthropic news](https://www.anthropic.com/news/claude-text-watermark)
  - Method: a SynthID-Text variant. "Nothing is added to the text and there are no hidden characters."
  - Detection API in **private preview**, for regulators, law enforcement, media, fact-checkers, independent researchers, educational orgs, EU civil society, and select enterprises.
  - Robustness: light editing "probably won't" remove it, a complete rewrite will, and grammar-only proofreading may leave it too faint. Claude translations are watermarked. It is sparser in factual passages and code. It "doesn't work well on small samples." No FPR is published.
  - A positive result shows only that Claude was involved. It can't separate "wrote" from "heavily edited."
  - C2PA signed credentials are attached to .png/.jpg/.svg files.
- Secondary coverage: the public checker at claude.com/check-content reads C2PA on files, not text. FIU's analysis says detection needs "about five sentences or more" and that teachers and the public cannot check text. — [haimaker](https://haimaker.ai/blog/claude-watermark-detection/); [FIU News](https://news.fiu.edu/2026/analysis-why-removing-claudes-watermark-is-harder-than-you-think)

**OpenAI** (primary source)
- (2024, older) The WSJ reported an internal watermark that was "99.9% effective" on enough unedited text, held back partly over user-churn concerns. OpenAI called it "trivial to circumvention by bad actors" and worried about disproportionate impact on some groups. — [TechCrunch 2024](https://techcrunch.com/?p=2819436); [Tom's Hardware](https://www.tomshardware.com/tech-industry/artificial-intelligence/openai-has-built-a-text-watermarking-method-to-detect-chatgpt-written-content-company-has-mulled-its-release-over-the-past-year)
- **5 Oct 2026:** "textGrain" announced. ChatGPT and Codex text is watermarked **in the EU only**, all plans, live **2 Dec 2026**. In the API it is opt-in, off by default, available globally. Azure, Bedrock and Vertex customers can opt in. Expanded paper and **code released on GitHub 8 Dec 2026**. — [OpenAI](https://openai.com/index/eu-text-provenance/); [textGrain report PDF](https://cdn.openai.com/pdf/e9508624-d767-41b6-a26d-e34ca798ada6/textgrain-entropy-calibrated-watermarking-for-language-model-text.pdf)
- Detector access is case by case for approved researchers and organisations. It is not public at launch. — [OpenAI](https://openai.com/index/eu-text-provenance/)
- OpenAI says textGrain "matched or exceeded" the alternatives it tested, including SynthID-Text. Quality cost was negligible: GPQA Diamond 94.44% unwatermarked vs 93.94% watermarked. — [OpenAI](https://openai.com/index/eu-text-provenance/)

**Meta and others**
- I found no confirmed text watermark for Meta's hosted Llama/Meta AI text. Meta applies C2PA plus invisible watermarks to images. For self-hosted open-weight models, the operator decides. — [InfoQ](https://infoq.com/news/2026/08/eu-ai-content-watermark); [akitaonrails (secondary)](https://akitaonrails.com/en/2026/08/16/anthropic-ai-watermark-how-to-beat-it/)

**C2PA for text**
- OpenAI's page describes C2PA only for images, and Anthropic's only for image/SVG files. Neither applies C2PA to plain text. — [OpenAI](https://openai.com/index/eu-text-provenance/); [Anthropic](https://www.anthropic.com/news/claude-text-watermark)

### Inferences
- In late 2026, a large and growing share of frontier-model text carries a hidden watermark: all new Claude output, Gemini, and EU ChatGPT. Detection, however, is siloed per vendor and gated. No single tool covers them all.
- Non-EU ChatGPT output, older models, open-weight models (Llama, Mistral, Qwen, DeepSeek run locally) and Meta AI text are generally unwatermarked. A missing watermark therefore says almost nothing.

### Gaps
- I did not research China's labeling measures (CAC, effective 1 Sep 2025, explicit plus implicit labels) or California law (SB 942 AI Transparency Act; AB 853) this session. The report writer should not state specifics without another source.
- I did not confirm Microsoft Copilot, Mistral or xAI text watermarking.
- Whether the Commission's adequacy assessment explicitly demands text watermarks or accepts alternatives (logging, fingerprinting) was not confirmed from the code text.

## Q4. Removal and spoofing attacks: success rates

### Takeaway
Removal is easy with paraphrasing, synonym replacement or translation. OpenAI's own data shows textGrain falls to 17% detection at 25% synonym replacement. Spoofing (forging a watermark onto human text) succeeded more than 80% of the time for under $50 against schemes once considered safe. This undermines using a positive watermark result as evidence.

### Cited Findings
- **OpenAI textGrain (own numbers):** at 1% FPR, detection is about 80% at 200 tokens and about 95% at 400 tokens (psychology content), and substantially lower for math. On 400-token passages, replacing **10%** of words with synonyms dropped detection from about **92% to 66%**; **25%** dropped it to **17%**. — [OpenAI](https://openai.com/index/eu-text-provenance/)
- **SynthID-Text (independent):** back-translation TPR 0.675 / FPR 0.225; DIPPER paraphrase FPR up to 0.23 (full table in Q2). — [arXiv 2508.20228](https://arxiv.org/html/2508.20228v2)
- **Watermark stealing / spoofing** (Jovanović, Staab, Vechev, ICML 2024): average **spoofing success above 80% for under $50**, against schemes previously considered safe. Scrubbing (removal) attacks also succeed. — [arXiv 2402.19361](https://www.arxiv.org/abs/2402.19361); [PMLR](https://proceedings.mlr.press/v235/jovanovic24a.html)
- Counterpoint: learning-based spoofs leave detectable artifacts, so spoofing may be less effective than first thought. — [arXiv 2410.02693](https://arxiv.org/abs/2410.02693v2)
- A generic, keyless removal attack worked on Kirchenbauer, Kuditipudi and Unigram. — [arXiv 2311.04378](https://arxiv.org/abs/2311.04378)
- InfoQ reports that translation chaining, paraphrase loops and outputs under about 60 tokens defeat detection, and that low-entropy outputs (boilerplate, config) can cause false positives. — [InfoQ](https://infoq.com/news/2026/08/eu-ai-content-watermark) (secondary, unverified)

### Inferences
- One pass through an unwatermarked model (a local open-weight LLM) defeats all of these deployed watermarks. Providers say so themselves: Anthropic says a complete rewrite removes it.

### Gaps
- I have no published spoofing-success numbers specifically against SynthID-Text, Claude's watermark or textGrain.

## Q5. Retrieval-based detection (Krishna et al. 2023): deployed anywhere?

### Takeaway
Retrieval worked well in the 2023 proof-of-concept: it caught 80–97% of paraphrases at 1% FPR. I found no evidence that any provider or commercial detector has deployed it publicly. The 2026 provider approaches are all watermarks.

### Cited Findings
- (2023, older) Retrieval over a database of the API's own generations detected **80–97% of DIPPER-paraphrased generations at 1% FPR**. The database held 15M generations. — [arXiv 2303.13408](https://arxiv.org/abs/2303.13408)
- The authors call it a proof-of-concept and say billion-scale use is realistic only inside an LLM provider's private database. They flag that popular-topic collisions hurt it at scale. They also note it raises privacy concerns from storing generations. — [arXiv 2303.13408 PDF](https://arxiv.org/pdf/2303.13408)
- OpenAI's Oct 2026 provenance post mentions no retrieval or logging approach for text. — [OpenAI](https://openai.com/index/eu-text-provenance/)
- Commercial detectors remain trained classifiers. For example, Pangram 4.2 (Dec 24, 2026) is a retrained model, not a lookup database. — [SiliconANGLE](https://siliconangle.com/2026/12/24/ai-generated-text-detector-pangram-releases-improved-system-to-catch-newest-frontier-models/)

### Inferences
- Privacy and retention costs make public retrieval services unlikely. Watermarks need no storage of user outputs, so regulators and providers chose them instead.

### Gaps
- Providers may run internal output-matching for abuse or trust-and-safety work, but nothing public confirms it.

## Q6. Can a local tool verify SynthID or any provider watermark without the key?

### Takeaway
No. Claude, Gemini and textGrain detection all require the provider's secret key, and the detectors are gated. A local tool can verify only watermarks it embedded itself with its own keys, or C2PA manifests on files. Any third-party claim to "detect the Claude/ChatGPT watermark" in text is not credible.

### Cited Findings
- SynthID config `keys` must stay private. The detector is trained per configuration on watermarked samples, which requires the keys. — [Hugging Face](https://huggingface.co/blog/synthid-text)
- Christ et al.: without the key, watermarked text is computationally indistinguishable from unwatermarked text, by design. — [arXiv 2306.09194](https://arxiv.org/abs/2306.09194)
- For Claude, only Anthropic's scanner can read the watermark, and access is a private preview. "No third-party service can verify Claude text accurately right now." — [FIU News](https://news.fiu.edu/2026/analysis-why-removing-claudes-watermark-is-harder-than-you-think); [haimaker](https://haimaker.ai/blog/claude-watermark-detection/)
- The OpenAI detector is not public. Approved researchers apply case by case, and it outputs only whether an OpenAI watermark was detected. — [OpenAI](https://openai.com/index/eu-text-provenance/)
- Google's public checks cover images, video and audio, and only Google-made content. — [Gemini Help](https://support.google.com/gemini/answer/16722517)

### Inferences
- textGrain code on GitHub (Dec 2026) and SynthID in Transformers let a local tool implement the schemes. Detecting *provider* output still needs the provider's keys.
- A key-less statistical heuristic, such as looking for n-gram bias, is theoretically ruled out for well-designed schemes (Christ et al.). At best it would confuse watermark signal with ordinary model-style signal.
- For a local forensic tool, the honest position is: "watermark verification requires the vendor's detector. Absence of evidence is not evidence."

### Gaps
- Whether Anthropic's detection API or OpenAI's detector will open to the general public or educators in 2027 is unknown.
