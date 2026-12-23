# Turkmen TTS Model Benchmark Results

All intelligibility numbers are **round-trip ASR** scores (`Pirnazar/whisper-large-v3-turbo-turkmen-ct2`): synthesize, transcribe, compare. They include the ASR's own errors.

## Golden Eval v2 (Issue #10) — current

- **Set:** `data/eval/golden_eval_v2.csv`, 163 sentences: 10 category sentences + 117 Common Voice 17.0 Turkmen `test` sentences (51 speakers, none used in training) + 36 Tier A val clips.
- **Metrics:** corpus-level CER/WER (total errors / total reference length) with bootstrap 95% CI (2,000 resamples); median RTF after a warm-up call; speaker similarity (WavLM x-vector cosine to the voice prompt); UTMOS (auxiliary only).
- **Run:** Kaggle kernel `eliotalderson00/tk-tts-eval-v2` v1, 1,059 s on GPU, `turkmen-tts-lab@cc3fad4`, `chatterbox-finetuning@2a6aba3`. Summary: `docs/results/eval_v2_summary.json`.
- **Scoring fix:** the kernel ran 166 sentences; 3 Common Voice sentences (`cv_0012`, `cv_0031`, `cv_0108`) contain letters outside the Turkmen alphabet (Cyrillic `е`/`о`, `C`, `ñ`) that the scoring normalizer drops from the reference. They are excluded from every number below (change < 0.15 points). The builder now filters such sentences.

| System | n | CER ↓ [95% CI] | WER ↓ [95% CI] | Median RTF ↓ | SIM | UTMOS² |
|---|---|---|---|---|---|---|
| Real recordings — Common Voice test | 117 | 8.04% [7.04, 8.99] | 38.34% [34.25, 42.28] | — | — | 2.24 |
| Real recordings — Tier A val | 36 | 9.55% [7.37, 12.00] | 39.05% [31.61, 46.64] | — | — | 2.61 |
| **MMS-VITS** (`facebook/mms-tts-tuk-script_latin`) | 163 | **6.22% [5.59, 6.91]** | **32.75% [29.31, 36.12]** | **0.036** | — | 3.18 |
| **Chatterbox LoRA 4ep** (408 steps) | 163 | 14.27% [13.14, 15.36] | 53.08% [49.84, 56.20] | 1.064 | 0.949³ | 3.05 |

CER by source:

| System | Golden (10) | Common Voice (117) | Tier A val (36) |
|---|---|---|---|
| MMS-VITS | 3.69% [1.72, 6.37] | 6.49% [5.78, 7.24] | 6.30% [4.95, 7.66] |
| Chatterbox LoRA 4ep | 13.52% [9.58, 18.49] | 14.24% [13.03, 15.51] | 14.67% [12.36, 17.31] |

### What this shows
1. **The ASR is not a floor on real speech.** It gets 8.0–9.6% CER on real human recordings, more than on MMS output (6.2%). Likely reason (not tested): Common Voice is read by volunteers on varied microphones, MMS output is one clean voice. Round-trip CER therefore measures "how easy is this audio for this ASR", not only pronunciation.
2. **Target update proposal:** the old goal "CER ≤ ~6%" came from MMS on 10 sentences (4.18%). On v2 the same MMS scores 6.22% [5.59, 6.91]. A fair goal is reaching MMS's interval with this ASR.
3. **Chatterbox LoRA 4ep is clearly worse than MMS** (CIs do not overlap), consistent with eval v1.
4. **Qwen3-TTS and F5-TTS are not in v2:** the Qwen3 checkpoint was not saved and the F5 checkpoint was lost (see below).

² UTMOS ranks real recordings (2.24) below synthetic speech (~3.1). It is not validated for Turkmen; do not use it to rank systems (the Uzbek F5-TTS study, arXiv 2612.07608, saw the same).
³ No real-vs-real SIM baseline (two clips of the same speaker) was measured, so whether 0.949 is good is unknown.

---

## Golden Eval v1 (10 sentences) — superseded

Golden Eval v1: **10 sentences**, mean of per-sentence CER/WER, no confidence interval (MMS per-sentence CER ranges 1.4–10.9%).

### v1 leaderboard

| Model | Mean CER ↓ | Mean WER ↓ | Median RTF ↓ | Mean RTF (raw) | Voice Cloning | Sample Rate | Status |
|---|---|---|---|---|---|---|---|
| **`facebook/mms-tts-tuk-script_latin`** (Baseline VITS, 36M) | **4.18%** | **18.97%** | **0.033** | 1.358¹ | ❌ No (1 voice) | 16 kHz | ✅ Measured (Issue #4) |
| **Chatterbox Standard LoRA** (`r=32, 4ep / 408 steps`) | 12.75% | 43.91% | 1.082 | 1.154 | ✅ Yes (6.2s ref) | 24 kHz | ✅ Measured (Issue #5) |
| **Qwen3-TTS 0.6B** (full SFT, `lr=2e-6`, 545 Tier A clips) | 25.12% | 72.28% | 2.321 | 2.386 | ✅ Yes (3s) | 24 kHz | ✅ Measured (Issue #6) |
| **F5-TTS (`F5TTS_v1_Base`)** | *Pending* | *Pending* | — | — | ✅ Yes | 24 kHz | ❌ Run failed at eval (Issue #6) |

¹ The raw MMS mean includes model loading on the first sentence (`tk_01`: `synth_sec = 67.7 s`, RTF 13.2). Without the first sentence the mean is 0.040. **MMS-VITS is ~30× faster than Chatterbox, not slower.**

Source of every number: `benchmark_report.json` in the Kaggle kernel outputs (`eliotalderson00/tk-tts-bench-mms-baseline`, `-chatterbox`, `-qwen3`). RTF was measured on Kaggle T4 and includes synthesis only.

### Per-sentence CER (%)

| ID | Category | MMS | Chatterbox | Qwen3 |
|---|---|---|---|---|
| tk_01 | diacritics | 3.6 | 12.5 | 35.7 |
| tk_02 | diacritics | 3.2 | 11.1 | 20.6 |
| tk_03 | diacritics (`ž`) | 10.9 | 23.6 | 18.2 |
| tk_04 | numbers | 4.1 | 12.3 | 35.6 |
| tk_05 | numbers | 2.0 | 14.8 | 32.7 |
| tk_06 | question | 4.6 | 13.9 | 24.6 |
| tk_07 | exclamation | 4.2 | 6.2 | 10.4 |
| tk_08 | conversational | 6.5 | 11.3 | 16.1 |
| tk_09 | tech | 1.4 | 5.5 | 21.9 |
| tk_10 | long-form | 1.5 | 16.2 | 35.3 |

## Sample audio
The WAV samples are **not** in git (`*.wav` is ignored). They are kept in the Kaggle kernel outputs and can be downloaded into the git-ignored `outputs/` folder:

```bash
bash scripts/fetch_kaggle_samples.sh   # needs the Kaggle CLI and your own Kaggle credentials
```

---

## F5-TTS run (Issue #6) — failed after training
- Kernel `eliotalderson00/tk-tts-bench-f5`, status `ERROR` (2026-12-09).
- Training **finished**: 8 epochs, **3,840 updates**, ~2.5 s/update on T4, frame batch 2,400, `lr=1e-5`, kernel runtime ~9,763 s (~2.7 GPU h).
- Evaluation then crashed: `from f5_tts.api import F5TTS` → `ModuleNotFoundError: No module named 'f5_tts'` (the editable install is not visible inside the already-running Python process).
- The checkpoint was written under `/tmp/F5-TTS/ckpts`, which Kaggle does not keep, so **it is lost** and no number exists.
- Context: a peer study fine-tuning F5-TTS for Uzbek used 9,600-frame batches and ~200k updates (arXiv 2612.07608). 3,840 updates is far below that, so a re-run with the same settings would likely not be representative.

---

## Run #2 Analysis: Chatterbox Standard LoRA (`chatterbox_lora_4ep`, Issue #5)
- **Training run:** `eliotalderson00/tk-tts-bench-chatterbox` (`COMPLETE`, `3,239` clips, `batch=4`, `grad_accum=8`, `4 epochs = 408 steps`, `fp16`). 408 steps took 1:28:15 (~13 s/step on T4).
- **Loss trajectory (still descending at stop):**
  `step 50: 9.07` → `step 100: 6.84` → `step 150: 6.28` → `step 200: 6.21` → `step 250: 6.05` → `step 300: 5.81` → `step 350: 5.65` → `step 400: 5.73`.
- **Best sentences:** `tk_09` (5.5% CER) and `tk_07` (6.2% CER). Worst: `tk_03` `Žurnalistiň` (23.6% CER).
- **Likely causes of 12.75% CER (hypotheses, not yet tested):**
  1. Only **408 optimizer steps**; new vocab embeddings (`704..2453`, incl. `ň, ş, ž`) started from mean initialization.
  2. 79% of the training clips are 16 kHz audio upsampled to 24 kHz, and their text is ASR-derived without a text–audio match check.
- The LoRA adapter is still available in the kernel outputs.

---

## Baseline Analysis: `facebook/mms-tts-tuk-script_latin`
- **Strong on:** clean literary text and normalized numbers (`tk_05`: 2.0%, `tk_09`: 1.4%, `tk_10`: 1.5% CER).
- **Weak spots:**
  1. `tk_03` (`Žurnalistiň ýazan...`): 10.9% CER / 37.5% WER — `ž` heard as `şurnaly issyň`.
  2. `tk_08` (`...wagt ýetmedi eken-ä`): 6.5% CER / 33.3% WER — conversational particles.
  3. `tk_06` (`...barýarsyňyz?`): 4.6% CER / 22.2% WER — interrogative suffix.
  4. Single 16 kHz voice, no voice cloning.
