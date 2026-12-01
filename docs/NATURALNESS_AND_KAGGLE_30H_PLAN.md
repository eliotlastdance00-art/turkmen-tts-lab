# Human-Like Realism (Tebigylyk) & Kaggle 30h/Week Compute Plan

## Part A: What Makes Fine-Tuned TTS Sound Truly Human (Not Robotic)

Based on 2025–2026 TTS research (`F5-TTS`, `Qwen3-TTS`, `Chatterbox`, `DLPO/RLHF`, `KIRAAT`, `Antalia-1`), synthetic/robotic output comes from **5 preventable mistakes**. Here is the exact engineering checklist:

### 1. Native 24 kHz+ Spectral Bandwidth (No Muffled 16 kHz Upsampling)
- Models like **Chatterbox**, **Qwen3-TTS**, and **F5-TTS** synthesize at **24 kHz**.
- If training data is phone-quality 8–16 kHz audio (`hf_4khz_ratio < 0.002`), the vocoder learns muffled sibilants (`s, ş, ç, z, ž`) and metallic buzz.
- **Rule:** Stage 1 can use 16 kHz clean speech (`rozumov/TurkmenSpeech`) to teach pronunciation/vocabulary, **but Stage 2 (Hero Voices) MUST use native 24 kHz / 48 kHz studio/audiobook speech**.

### 2. Preserve Natural Breaths & Micro-Pauses (VAD Padding)
- Over-aggressive silence trimming (`0 ms`) forces the model to speak non-stop without breathing — listeners immediately perceive it as robotic.
- **Rule:** Keep **150–250 ms** natural lead/trail padding (`speech_pad_ms=180`), and keep clips containing natural comma/sentence pauses (`2.5s–12s` complete phrases).

### 3. Punctuation Restoration Is Non-Negotiable
- Our validation showed `rozumov/TurkmenSpeech` has **0 punctuation**.
- Without `, . ? ! :`, the model never learns falling sentence endings, comma breaths, or rising Turkmen question contours (`...barýarsyňyz?`).
- **Rule:** Restore punctuation on ASR transcripts before Stage 1/2 training, and anchor with naturally punctuated corpora (`derkar00/turkmen-tts-clean`, Common Voice, audiobooks).

### 4. Careful Audio Enhancement (Clean Without Over-Processing)
- Background music, room echo, and hiss ruin vocoder fidelity.
- However, aggressive denoising/enhancement degrades speaker timbre similarity (`arXiv:2602.05770`).
- **Rule:** Prefer **naturally clean studio/podcast recordings** (`DNSMOS OVRL >= 3.2`, `SNR >= 25 dB`) over heavily denoised noisy clips. Keep Demucs-separated TikTok vocals **only** in Stage 1 if `DNSMOS OVRL >= 2.8`. Never mix singing songs into speaking TTS!

### 5. Low-LR LoRA Adaptation + Multi-Speaker-to-Studio 2-Stage Curriculum
- Fine-tuning large neural TTS models aggressively causes **catastrophic forgetting** (losing natural voice dynamics).
- **Proven hyperparameters:**
  - **Qwen3-TTS (0.6B / 1.7B):** LoRA `r=32`, LR `2e-5` (or full SFT `<= 2e-6`, never `1e-5`!).
  - **Chatterbox (0.5B / Turbo):** LoRA `r=32, alpha=64`, train `text_emb` + `text_head`, `batch_size=4, grad_accum=4`.
  - **F5-TTS (~336M):** `lr=1e-5`, `warmup=300`, `batch_size=4, grad_accum=4`.

### 6. Inference-Time Realism Tuning (Zero Extra Training Cost!)
- **Reference Audio Prompt (`10–15s`):** Must be crystal clear, native 24 kHz, emotionally expressive, ending on a natural pause (`arXiv:2610.40372`). Bad reference = robotic clone.
- **Sampling Controls:**
  - **Never use greedy / near-zero temperature** (`temp < 0.4` sounds flat and robotic).
  - **Chatterbox:** `temperature=0.8`, `exaggeration=0.50–0.65`, `cfg_weight=0.55–0.70`, `repetition_penalty=1.3–1.8`.
  - **Qwen3-TTS:** `temperature=0.75–0.85`, `top_p=0.92`, plus natural language style instructions (`instruct=...`).
  - **F5-TTS:** `nfe_step=16–32` (higher NFE = cleaner fidelity), Sway Sampling enabled.
- **Best-of-3 Reranking (Production Polish):** Generate 3 seeds -> score with **Turkmen Whisper CER** + **UTMOS/DNSMOS** -> return the cleanest, most natural take automatically.

---

## Part B: Kaggle 30 GPU-Hours/Week Execution Budget

Kaggle gives **30 GPU hours/week** (T4 x2 or P100 16GB) + **unlimited CPU notebooks**.
**Golden Rule:** NEVER spend GPU hours on downloading, ffmpeg, VAD, or CSV cleaning!

### Week 1 — Data Prep (0h GPU) + Multi-Model Benchmark (~18h GPU, 12h buffer)
| Task | Compute | Est. Time | Deliverable |
|---|---|---|---|
| **W1.1** Download & validate `rozumov/TurkmenSpeech` (`000..014` existing WAVs) + `derkar00/turkmen-tts-clean` + `derkarhanak/turkmen-tts-dataset-16k` -> filter 5h Benchmark Subset | **Kaggle CPU** | 0h GPU | Clean `tk_5h_bench` Kaggle Dataset |
| **W1.2** Run `mms-tts-tuk-script_latin` baseline + Turkmen Whisper CER/WER eval | **Kaggle T4** | **1h GPU** | Baseline CER/WER/RTF report |
| **W1.3** Fine-tune **Chatterbox Multilingual / Turbo (LoRA r=32)** on `tk_5h_bench` (10 epochs) + eval | **Kaggle T4** | **5h GPU** | Checkpoints + eval WAVs |
| **W1.4** Fine-tune **Qwen3-TTS 0.6B (LoRA r=32)** on `tk_5h_bench` + eval | **Kaggle T4** | **6h GPU** | Checkpoints + eval WAVs |
| **W1.5** Fine-tune **F5-TTS** on `tk_5h_bench` + eval | **Kaggle T4** | **6h GPU** | Checkpoints + eval WAVs |
| **Decision Gate** | Human + Script | 0h GPU | Pick **#1 Winner Architecture** |

### Week 2 — Full Stage 1 Multi-Speaker Base (~24h GPU, 6h buffer)
| Task | Compute | Est. Time | Deliverable |
|---|---|---|---|
| **W2.1** Curate 30–50h clean Turkmen (`rozumov 000..014` + `VoxLingua107 tk` + YouTube audiobooks/podcasts) + ECAPA-TDNN speaker clustering + punctuation restoration | **Kaggle CPU + 2h GPU ASR** | **2h GPU** | `turkmen-tts-stage1-40h` Dataset |
| **W2.2** Stage 1 Training on Winning Model (split into 3 x ~7h checkpointed runs, auto-pushed to HF/Kaggle Dataset) | **Kaggle T4 x2** | **22h GPU** | Stage 1 Multi-Speaker Checkpoint |

### Week 3 — Stage 2 Human-Realism Studio Fine-Tuning (~16h GPU)
| Task | Compute | Est. Time | Deliverable |
|---|---|---|---|
| **W3.1** Curate 5–10h **native 24 kHz+ Studio/Audiobook** Hero Voices (`SNR >= 25dB`, `DNSMOS >= 3.2`, full punctuation) | **Kaggle CPU** | 0h GPU | `turkmen-tts-stage2-studio` |
| **W3.2** Stage 2 Low-LR Fine-Tuning from Stage 1 checkpoint (2–3 Hero Voices + Zero-Shot Cloning) | **Kaggle T4** | **10h GPU** | Production Stage 2 Weights |
| **W3.3** Inference Hyperparameter Sweep (`temp`, `cfg_weight`, `exaggeration`, `nfe_step`) + Blind MOS + Export for `turkmen_voice` app | **Kaggle T4** | **6h GPU** | Final Production Turkmen TTS |
