# Turkmen TTS Model Benchmark Results (Golden Eval Set)

Standardized 10-category evaluation suite (`src/eval/benchmark_tts.py`) scored via **Round-Trip Turkmen ASR** (`Pirnazar/whisper-large-v3-turbo-turkmen`) + **RTF**.

## Leaderboard

| Model | Mean CER ↓ | Mean WER ↓ | Mean RTF ↓ | Voice Cloning | Sample Rate | Status |
|---|---|---|---|---|---|---|
| **`facebook/mms-tts-tuk-script_latin`** (Baseline VITS, 36M) | **4.18%** | **18.97%** | 1.358 | ❌ No (1 robotic voice) | 16 kHz | ✅ Measured (Kaggle T4) |
| **Chatterbox Standard LoRA** (`r=32, 4ep / 408 steps`) | **12.75%** | **43.91%** | **1.154** | ✅ Yes (6.2s ref) | **24 kHz** | ✅ Measured (Issue #5) |
| **Qwen3-TTS 0.6B (SFT `lr=2e-6`)** | **25.12%** | **72.28%** | 2.386 | ✅ Yes (3s) + Emotion | **24 kHz** | ✅ Measured (Issue #6) |
| **F5-TTS (`F5TTS_v1_Base`)** | *Pending* | *Pending* | — | ✅ Yes (<12s) | 24 kHz | 🟡 Issue #7 |

---

## Run #2 Analysis: Chatterbox Standard LoRA (`chatterbox_lora_4ep`, Issue #5)
- **Training run:** `eliotalderson00/tk-tts-bench-chatterbox` v5 (`COMPLETE` on Kaggle GPU, `3,239` clips, `batch=4`, `grad_accum=8`, `4 epochs = 408 steps`, `fp16`).
- **Loss trajectory (still descending rapidly at stop!):**
  `step 50: 9.07` → `step 100: 6.84` → `step 150: 6.28` → `step 200: 6.21` → `step 250: 6.05` → `step 300: 5.81` → `step 350: 5.65` → `step 400: 5.73`.
- **Golden Eval highlights (first fine-tuned 24 kHz neural Turkmen TTS):**
  - Strongest on `tk_09` (**5.48% CER**, `27.27% WER` — *"Emeli aň we ses tehnologiýalary..."*) and `tk_07` (**6.25% CER**, `42.86% WER` — *"Berekella!..."*).
  - Faster than MMS-VITS (**Mean RTF `1.154`** vs `1.358`) with expressive 24 kHz voice cloning.
- **Why CER is 12.75% (root causes identified for Stage 1 if selected):**
  1. Only **408 optimizer steps** on a previously unseen language where **1,750 new vocab embeddings** (`704..2453`, including `ň, ş, ž`) started from mean initialization (`tk_03` `Žurnalistiň` → `23.6% CER`).
  2. Needs **1,500–3,000+ steps** (e.g., `grad_accum=2` or Full T3 FT rather than 408-step LoRA) to converge grapheme-to-speech alignment.
- Sample audio outputs saved locally in `outputs/chatterbox_lora_4ep/`.

---

## Baseline Analysis: `facebook/mms-tts-tuk-script_latin`
- **Strong on:** Clean literary & normalized numbers (`tk_05`: **2.0% CER**, `tk_09`: **1.4% CER**, `tk_10`: **1.5% CER**).
- **Weaknesses to beat with our Advanced TTS:**
  1. `tk_03` (`Žurnalistiň ýazan...`): **10.9% CER / 37.5% WER** — struggles with `ž` (`şurnaly issyň`).
  2. `tk_08` (`...wagt ýetmedi eken-ä`): **6.5% CER / 33.3% WER** — struggles with conversational particles (`eken-ä` → `zekene`).
  3. `tk_06` (`...barýarsyňyz?`): **4.6% CER / 22.2% WER** — interrogative suffix clarity (`barýar syňar`).
  4. Single 16 kHz robotic voice with no zero-shot cloning or expressiveness.
