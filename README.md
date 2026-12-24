# 🎙️ Turkmen TTS Lab (`turkmen-tts-lab`)

**Advanced Turkmen (Türkmençe) Text-to-Speech Research, Multi-Platform Audio Curation, Model Benchmarking & Kaggle Fine-Tuning Pipeline.**

## 🎯 Project Vision (2-Stage Roadmap)
1. **Model Benchmarking First:** Systematically evaluate candidate open-source TTS architectures on a standardized Turkmen evaluation suite before committing full compute:
   - `facebook/mms-tts-tuk-script_latin` (Baseline VITS, 36M)
   - **Chatterbox Multilingual / Turbo** (0.5B / 350M, MIT, LoRA + vocab extension, ideal for Kaggle 16GB)
   - **Qwen3-TTS** (0.6B / 1.7B, Apache 2.0, LoRA, 3s voice cloning + NL emotion instructions)
   - **F5-TTS** (~336M, Flow Matching, zero-shot voice cloning)
   - **Orpheus-TTS** (3B, SNAC + LoRA, optional high-VRAM expressive benchmark)
2. **Two-Stage Training Strategy:**
   - **Stage 1 (Multi-Speaker Foundation):** Train on 30–80h of cleaned, speaker-clustered Turkmen speech to master Turkmen phonetics (`ä, ö, ü, ý, ň, ş, ç, ž`), agglutinative stress, prosody, and zero-shot voice cloning.
   - **Stage 2 (Studio-Quality Target Voices):** Fine-tune on 5–15h of ultra-clean studio / audiobook narration for natural, expressive, production-grade Turkmen voices.

---

## 📁 Repository Structure
```text
turkmen-tts-lab/
├── configs/
│   ├── turkmen_pipeline.yaml        # Dataset sources, QC thresholds & training configs
│   └── turkmen_youtube_sources.txt  # Curated YouTube audiobook URLs
├── docs/
│   ├── MASTER_PLAN.md               # Data inventory, platform strategy & roadmap
│   ├── NATURALNESS_AND_KAGGLE_30H_PLAN.md  # Naturalness checklist & Kaggle GPU budget
│   ├── DATA_VALIDATION_REPORT.md    # Verified dataset audit & corpus builds
│   └── BENCHMARK_RESULTS.md         # Golden Eval results (source of truth for numbers)
├── notebooks/
│   ├── 01_kaggle_data_audit_and_prep.ipynb
│   └── 02_kaggle_tts_benchmark.ipynb
├── scripts/
│   ├── fetch_kaggle_samples.sh      # Download eval WAVs from Kaggle into outputs/
│   ├── kaggle_cpu_prep/             # Corpus v1 build (CPU kernel)
│   ├── kaggle_yt_prep/              # YouTube audiobook harvest (CPU kernel)
│   ├── kaggle_yt_corpus_v2/         # YouTube corpus v2 manifest: dual ASR + QC + speaker (GPU kernel, 11c)
│   ├── kaggle_asr_calibration/      # Dual-ASR agreement calibration on human-transcribed clips (11b)
│   ├── kaggle_bench_mms/            # MMS-VITS baseline eval (v1)
│   ├── kaggle_eval_v2/              # Golden Eval v2: ASR floor + MMS + Chatterbox (GPU kernel)
│   ├── kaggle_train_chatterbox/     # Chatterbox LoRA fine-tune + eval
│   ├── kaggle_train_qwen3tts/       # Qwen3-TTS 0.6B SFT + eval
│   └── kaggle_train_f5tts/          # F5-TTS fine-tune + eval
├── src/
│   ├── text/
│   │   ├── turkmen_normalizer.py    # Turkmen Latin & number-to-words normalizer
│   │   └── turkmen_punctuator.py    # Rule-based punctuation & capitalization restorer
│   ├── data/
│   │   ├── discover_datasets.py     # Stream-inspect HF & Kaggle Turkmen datasets
│   │   ├── validate_turkmen_data.py # Dataset integrity validation
│   │   ├── build_clean_corpus.py    # Corpus v1 builder (Tier A + Tier B)
│   │   ├── qc/                      # Corpus v2 QC: bandwidth, LUFS, DNSMOS P.835, per-clip report
│   │   ├── asr_agreement.py         # Dual-ASR agreement scoring + threshold table (11b)
│   │   ├── corpus_v2.py             # Manifest v2 rows, speaker consistency, selection table (11c)
│   │   ├── collect_media.py         # Multi-platform collector (yt-dlp + Demucs)
│   │   └── audio_pipeline.py        # Resample, VAD, SNR QC helpers
│   └── eval/
│       ├── benchmark_tts.py         # Golden Eval runner: run_benchmark, run_asr_floor
│       ├── eval_set.py              # EvalItem, 10 category sentences, CSV load/save
│       ├── build_eval_set.py        # Build eval v2 from Common Voice test + Tier A val
│       ├── metrics.py               # Corpus CER/WER, bootstrap CI, RTF summary
│       ├── summary.py               # Per-sample results and report summary
│       ├── asr.py                   # Turkmen round-trip ASR
│       ├── audio_io.py              # Audio loading and resampling
│       └── audio_scorers.py         # Speaker similarity (WavLM) and UTMOS
├── tests/
│   ├── test_normalizer.py
│   ├── test_punctuator.py
│   ├── test_eval_metrics.py
│   ├── test_eval_set.py
│   ├── test_eval_summary.py
│   ├── test_data_qc.py
│   └── test_benchmark_runner.py     # needs soundfile + scipy
└── requirements.txt
```

---

## ⚡ Quickstart

### 1. Local Setup
```bash
git clone https://github.com/eliotlastdance00-art/turkmen-tts-lab.git
cd turkmen-tts-lab
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

### 2. Inspect Existing Turkmen Datasets (No Heavy Download)
```bash
python -m src.data.discover_datasets --preview-samples 3
```

### 3. Normalize Turkmen Text (Numbers, Dates, Diacritics)
```python
from src.text.turkmen_normalizer import TurkmenNormalizer

norm = TurkmenNormalizer()
print(norm.normalize_for_tts("2026-nji ýylyň 1-nji dekabrynda 1500 manat töledik."))
```

### 4. Kaggle Workflow
Use `notebooks/01_kaggle_data_audit_and_prep.ipynb` and `notebooks/02_kaggle_tts_benchmark.ipynb` on Kaggle **T4 x2** or **P100 (16GB)** GPUs. Store your `HF_TOKEN` and `KAGGLE_KEY` strictly in **Kaggle Secrets** — never commit credentials to Git.
