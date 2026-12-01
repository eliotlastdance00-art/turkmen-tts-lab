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
│   └── turkmen_pipeline.yaml        # Dataset sources, QC thresholds & training configs
├── docs/
│   └── MASTER_PLAN.md               # Deep-dive Big Search report, platform strategy & roadmap
├── notebooks/
│   ├── 01_kaggle_data_audit_and_prep.ipynb   # Kaggle notebook: dataset audit & curation
│   └── 02_kaggle_tts_benchmark.ipynb         # Kaggle notebook: TTS benchmark & LoRA fine-tuning
├── src/
│   ├── text/
│   │   └── turkmen_normalizer.py    # Turkmen Latin & number-to-words normalizer
│   ├── data/
│   │   ├── discover_datasets.py     # Stream-inspect HF & Kaggle Turkmen datasets
│   │   ├── collect_media.py         # Multi-platform collector (yt-dlp + Demucs vocal isolation)
│   │   └── audio_pipeline.py        # Resample, VAD, SNR/DNSMOS QC, ECAPA speaker clustering, Whisper ASR
│   └── eval/
│       └── benchmark_tts.py         # Unified Turkmen TTS benchmark harness (CER/WER/RTF/Sim)
├── tests/
│   └── test_normalizer.py           # Unit tests for Turkmen text & number normalization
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
