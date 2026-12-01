# Turkmen TTS Model Benchmark Results (Golden Eval Set)

Standardized 10-category evaluation suite (`src/eval/benchmark_tts.py`) scored via **Round-Trip Turkmen ASR** (`Pirnazar/whisper-large-v3-turbo-turkmen`) + **RTF**.

## Leaderboard

| Model | Mean CER ↓ | Mean WER ↓ | Mean RTF ↓ | Voice Cloning | Sample Rate | Status |
|---|---|---|---|---|---|---|
| **`facebook/mms-tts-tuk-script_latin`** (Baseline VITS, 36M) | **4.18%** | **18.97%** | 1.358 | ❌ No (1 robotic voice) | 16 kHz | ✅ Measured (Kaggle T4) |
| **Chatterbox Multilingual / Turbo (LoRA)** | *Pending* | *Pending* | — | ✅ Yes (6–10s) | 24 kHz | 🟡 Issue #5 |
| **Qwen3-TTS 0.6B (LoRA)** | *Pending* | *Pending* | — | ✅ Yes (3s) + Emotion | 24 kHz | 🟡 Issue #6 |
| **F5-TTS (~336M)** | *Pending* | *Pending* | — | ✅ Yes (<12s) | 24 kHz | 🟡 Issue #6 |

---

## Baseline Analysis: `facebook/mms-tts-tuk-script_latin`
- **Strong on:** Clean literary & normalized numbers (`tk_05`: **2.0% CER**, `tk_09`: **1.4% CER**, `tk_10`: **1.5% CER**).
- **Weaknesses to beat with our Advanced TTS:**
  1. `tk_03` (`Žurnalistiň ýazan...`): **10.9% CER / 37.5% WER** — struggles with `ž` (`şurnaly issyň`).
  2. `tk_08` (`...wagt ýetmedi eken-ä`): **6.5% CER / 33.3% WER** — struggles with conversational particles (`eken-ä` → `zekene`).
  3. `tk_06` (`...barýarsyňyz?`): **4.6% CER / 22.2% WER** — interrogative suffix clarity (`barýar syňar`).
  4. Single 16 kHz robotic voice with no zero-shot cloning or expressiveness.
