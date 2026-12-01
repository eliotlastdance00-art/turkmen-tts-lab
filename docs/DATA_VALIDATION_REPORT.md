# Turkmen TTS Data Validation Report (Step 1 Verified Audit)

This report contains **live-verified validation results** obtained by inspecting the actual Hugging Face APIs, Kaggle dataset downloads, metadata schemas, and WAV waveforms.

---

## 1. Critical Discoveries (What Failed vs. What Actually Works)

| Dataset | Status | Real Findings | Action Taken |
|---|---|---|---|
| `mamed0v/TurkmenSpeech` | **HTTP 401 Unauthorized** | No longer publicly accessible without private access/token | Removed as primary public source; replaced by `rozumov/TurkmenSpeech` + `TalTechNLP/voxlingua107_wds` |
| `rozumov/TurkmenSpeech` | **Public (`gated=False`), PARTIAL UPLOAD** | `metadata.csv` lists **119,847 rows (251.86 h)**, **ONLY 15,000 WAVs (`data/wavs/000..014`) are actually uploaded (~31 h)**; rows beyond `014` return `404` and HF Parquet auto-conversion only contains partial shard `0000.parquet` | Pipeline must filter `metadata.csv` strictly against existing `000..014` files (or verify HTTP 200 / local existence) before training |
| `derkar00/turkmen-tts-clean` | **Public (`gated=False`), READY** | **732 human-validated clips** (~1.1 h), 2 clean speakers (`545` female, `187` male), **full Turkmen punctuation & capitalization**, `up_votes: 3–9` | **Gold Seed Dataset** for Stage 2 calibration, punctuation benchmarks, and dual-voice smoke tests |
| `derkarhanak/turkmen-tts-dataset-16k` (Kaggle) | **Public, READY (36 MB zip)** | **330 clips (0.40 h)**, 1 speaker (`SPEAKER_02`), high SNR (**median 41.9 dB**, 0 clipping), **colloquial unpunctuated text with ASR typos**, band-limited (`hf_4khz_ratio = 0.0003`) | Useful for fast pipeline smoke-tests; **not suitable** as sole Stage 2 studio realism target without punctuation cleanup & 24kHz audio |
| `TalTechNLP/voxlingua107_wds` (`train/tk`) | **Public (`gated=False`), READY** | **59 `.tar` shards (~10 GB, ~81.8 h)** of YouTube Turkmen audio (unlabeled) | Pseudo-label with `Pirnazar/whisper-large-v3-turbo-turkmen-ct2` + dual-ASR gate to unlock 30–50+ clean hours |
| `derkar00/turkmen-conversational-speech` | **Manual Gated** | **28.91 h** (11,316 clips, 16 kHz FLAC), conversational YouTube/podcasts/Reels | Request HF access manually for conversational prosody boost |
| `Atamyrat2005/turkmen-audio-dataset` | **Public, TSV-ONLY** | Contains `train/dev/test.tsv` metadata only — **no audio files included** | Do not rely on this repo for audio |

---

## 2. Detailed Statistical Audit of `rozumov/TurkmenSpeech` (`metadata.csv`)
Inspected **all 119,847 rows** (`38.3 MB` CSV):
- **Total listed duration:** `251.86 hours` across **482 unique YouTube sources**.
- **Duration distribution (critical bugs caught!):**
  - `< 1.0s`: `7,214` clips (too short — breaks alignment)
  - `1.0 – 2.0s`: `12,469` clips
  - **`2.0 – 15.0s` (TTS Sweet Spot):** `88,546` clips (`158.42 h`)
  - `15.0 – 30.0s`: `9,438` clips
  - **`> 30.0s` (OOM / Truncation Crash Risk):** `2,180` clips (max clip is **`993.94 seconds` = 16.5 minutes!**)
- **Text anomalies caught:**
  - `121` rows have **empty text**
  - **`0` rows have punctuation** (all lowercase, no `. , ? !` — hurts TTS intonation & pause learning!)
  - `0` Cyrillic, `0` Turkish `ğ/ı`, `0` unexpanded digits (clean 30-letter Turkmen Latin!)
  - Median speaking rate: `17.05 chars/sec` (P5 = `9.88`, P95 = `20.10`).
- **Speaker ID:** All `119,847` rows say `unknown` — **ECAPA-TDNN speaker clustering is mandatory**.
- **Audio spot-check (existing WAVs in `000`):** `16 kHz`, SNR ranges from `14.9 dB` to `28.3 dB`, 0 clipping, `hf_4khz_ratio = 0.001–0.007`.

---

## 3. Detailed Acoustic & Text Audit of Kaggle `derkarhanak/turkmen-tts-dataset-16k`
Inspected **all 330 WAV files**:
- **Duration:** `0.399 hours` (`min 1.50s`, `median 3.71s`, `max 9.80s`), `0` empty transcripts.
- **Acoustic cleanliness:** Median SNR `41.9 dB` (`P10 = 26.3 dB`), `0` clipping clips — **very clean**, likely enhanced/denoised (`enhanced_SPEAKER_02_*.wav`).
- **Caveats:**
  - `hf_4khz_ratio = 0.0003` (heavily low-passed / upsampled-like spectrum — sounds dull compared to native 24 kHz studio voice).
  - Text contains unpunctuated colloquial spellings/typos (e.g. `iňň ulumin uslamynyň`, `az zazdan`).

---

## 4. Immediate Action Plan Based on Validation
1. **Build Verified Stage 1 Base (~40–60h):**
   - Pull all **15,000 verified existing WAVs** (~31h) from `rozumov/TurkmenSpeech` (`000..014`) + filter strictly to `2–15s`, `SNR >= 16 dB`, `6–22 chars/sec`.
   - Pseudo-label & filter `TalTechNLP/voxlingua107_wds` (`train/tk`, 59 shards) + curate fresh **24 kHz+ YouTube Turkmen audiobooks & podcasts** via `collect_media.py`.
2. **Restore Punctuation Before Training:**
   - Run a lightweight punctuation restoration pass (or keep `derkar00/turkmen-tts-clean` as punctuation-rich anchor) so the TTS learns natural pauses and question inflection.
3. **Collect Native 24 kHz+ Studio Data for Stage 2:**
   - Do **not** rely solely on 16 kHz band-limited audio for final voice realism; harvest native 24 kHz / 48 kHz YouTube audiobooks/podcasts (`SNR >= 25 dB`, `DNSMOS OVRL >= 3.2`).

---

## 5. Completed CPU Corpus Builds (`0.00` Kaggle GPU Hours)

1. **`eliotalderson00/tk-tts-data-prep-cpu` v2 (Labeled Benchmark Corpus — Issue #2, CLOSED):**
   - **3,409 clips (`6.168 hours`, `0.84 GB`)**, 24 kHz mono PCM16, 150 ms breath/pause padding, median SNR **`23.73 dB`**.
   - Splits: `3,239 train / 170 val` across `68` speakers/sources (`724` Tier A `derkar00` + `2,685` Tier B `rozumov 000..014` with punctuation restored).
2. **`eliotalderson00/tk-tts-yt-audiobooks-cpu` v1 (Native 24 kHz Studio Audiobooks — Issue #3, CLOSED):**
   - Harvested **9/10** curated Turkmen YouTube audiobooks (`yt-dlp` -> 24 kHz mono -> Silero VAD -> acoustic QC).
   - **11,812 total clips (`16.345 hours`, `2.15 GB`)**; **`11,602 clips (16.151 hours)`** pass `passed_qc & SNR >= 18 dB` with **median SNR `32.21 dB`**, `0.0` median clipping:
     - **Setdar Abdyýew** (`xmdHL11xHdw`, `UOwbsF_i8xg`, `NS2wlILQSLQ`): `9,146` clips (`13.541 hours`)
     - **Batyr Çaryýew** (`4jFaStJ-e3I`, `89jXY4GPJq4`, `eR-PeR6rlyY`, `7G-MGumfkH0`, `SSSl-mzrHJs`): `2,445` clips (`2.601 hours`)
     - **MilliMiras** (`nU29uOIwzAs`): `11` clips (`0.009 hours`)
   - Combined 24 kHz clean pool ready on Kaggle: **`22.32 hours` (`15,011` clean clips)** at **`0.00` GPU hours** spent on data prep.

