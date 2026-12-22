# Turkmen Advanced TTS — Master Plan & Multi-Platform Data Strategy

## 1. Big Search Inventory (Verified Public Resources)

### 1.1 Turkmen Speech & Audio Datasets
| Source / Repo | Volume | Sample Rate | Speakers | Labels / Text | License | Best Use in TTS |
|---|---|---|---|---|---|---|
| `mamed0v/TurkmenSpeech` (HF) / `rozumov/TurkmenSpeech` | **251.8 h** (119,847 clips) | 16 kHz | Unknown (`speaker_id` missing — cluster with ECAPA-TDNN!) | Turkmen Latin transcripts (news, interviews, narration) | CC BY-NC 4.0 | **Stage 1 Multi-Speaker Base** (after strict DNSMOS/music filtering & speaker clustering) |
| `derkar00/turkmen-conversational-speech` (HF, gated) | **28.9 h** (11,316 clips) | 16 kHz FLAC | Unlabeled multi-speaker (split by `source_id`) | Gemini / Whisper-drafted + partly human-verified | Non-commercial research | Spontaneous/conversational prosody & dialogue fine-tuning |
| **Mozilla Common Voice 27.0 (`tk`)** | **7.79 h** (5,092 clips; 3.1 h validated) | MP3 (resamp. 24 kHz) | 151 speakers | Human-read validated sentences | CC0-1.0 | Clean multi-speaker evaluation & commercial-safe seed |
| `TalTechNLP/voxlingua107_wds` (`tk` split) | **~85 h** (81.8 h net) | 16 kHz | Unlabeled YouTube clips | Language-ID only (no transcripts) | CC-BY-4.0 | Pseudo-label with Turkmen Whisper + strict alignment for extra speaker diversity |
| `derkarhanak/turkmen-tts-dataset-16k` (Kaggle) | **~24 min** (330 clips) | 16 kHz mono | Single speaker (`SPEAKER_02`) | Human-verified Turkmen Latin | Check Kaggle card | Fast sanity-check & Stage 2 single-speaker smoke test |
| `instinct1912/multilingual-tts-selected-speech` (HF, gated) | Partial `turkmen` shards | WAV | Tagged `spk` + `instruct` | Structured TTS fields | Gated | Inspect quality/format if access approved |

### 1.2 Pretrained Turkmen ASR & TTS Models (Essential Tools!)
| Model | Role | Notes |
|---|---|---|
| `Pirnazar/whisper-large-v3-turbo-turkmen-ct2` | **Auto-transcription & Round-trip Eval** | Fine-tuned on `mamed0v/TurkmenSpeech`; fast CTranslate2 export |
| `Pirnazar/whisper-large-v3-turbo-turkmen-conversational-ct2` | **Conversational ASR** | Fine-tuned on `derkar00/turkmen-conversational-speech`; ideal for YouTube/TikTok talk |
| `derkar00/whisper-small-turkmen-ct2` | **Lightweight Cross-Check ASR** | Fast 2nd-opinion verifier to filter out ASR hallucinations |
| `facebook/mms-tts-tuk-script_latin` | **Baseline TTS (36.3M VITS)** | Already supports Turkmen Latin natively; baseline for our benchmark |
| `Pirnazar/mms-1b-turkmen` | **CTC Forced Alignment / Verifier** | Useful for audio-text alignment and WER/CER scoring |

### 1.3 Related Oghuz Turkic Transfer Advantage
Turkmen (`tuk`) belongs to the **Oghuz branch** alongside **Turkish (`tur`)** and **Azerbaijani (`aze`)**.
- Recent 2026 low-resource TTS research (*"Adapting Large-Scale Neural TTS Models to Low-Resource Languages"*, Springer 2026) demonstrated on **Azerbaijani** (~27h audiobook data) that:
  - **LoRA ($r=32$)** on neural codec/LLM TTS matches full fine-tuning without catastrophic forgetting.
  - Learning rate stability matters: e.g. for **Qwen3-TTS (1.7B)**, $\eta = 10^{-5}$ caused forgetting while $\eta = 2 \times 10^{-6}$ stabilized; **Orpheus-TTS (LoRA)** achieved highest MOS ($4.31 \pm 0.11$), and **Fish-Speech** achieved strong MOS ($4.08 \pm 0.13$).
- Starting from **Turkish** or **multilingual** checkpoints (like **Chatterbox Multilingual** which natively supports Turkish, or **Qwen3-TTS** / **F5-TTS**) dramatically accelerates Turkmen convergence compared to training from scratch.

---

## 2. Multi-Platform Turkmen Audio Collection Blueprint

Not all audio platforms yield usable TTS data equally. Below is the exact engineering strategy for each platform:

### 2.1 YouTube (Highest ROI — Target: 100–300+ clean hours)
- **What to target:**
  - Turkmen **audiobooks / ertekiler / edebiyat** (clean single-speaker studio narration -> goldmine for Stage 2!).
  - **Podcasts & long-form interviews** (e.g. *Jikme-Jik*, tech/education channels, storytelling -> goldmine for conversational prosody).
  - **News broadcasts / documentaries** (clear diction, standard pronunciation).
- **Avoid:** Music videos, noisy street vlogs, heavy background soundtracks.
- **How to process:** `yt-dlp` audio download -> 24 kHz mono WAV -> `htdemucs` music check/removal -> Silero VAD segmentation (2.5s–15s) -> ECAPA-TDNN speaker clustering -> `Pirnazar/whisper-large-v3-turbo-turkmen-ct2` transcription -> `derkar00/whisper-small-turkmen-ct2` agreement filter -> DNSMOS P.835 quality gate.

### 2.2 TikTok & Instagram Reels (High Expressiveness — Target: 10–30 clean hours)
- **What to target:** Spoken storytelling, comedy skits, educational explainers, cooking/lifestyle narration, poetry recitations.
- **Challenges:** Heavy background music, overlapping voices, clipped phone microphones, short 15–60s clips, code-switching (Turkmen + Russian/Turkish).
- **How to process:**
  1. Download via `yt-dlp` (with source URL metadata for attribution).
  2. Run **Demucs (`htdemucs`)** 2-stem vocal separation (`--two-stems=vocals`). Compute vocal-to-accompaniment energy ratio: reject clips where accompaniment dominates or vocal artifacts appear.
  3. Run **Language Identification (LID)** (`silero-lang` / Whisper LID) to filter out pure Russian/Turkish/English clips.
  4. Apply strict **DNSMOS P.835** (`OVRL >= 2.8`, `SIG >= 3.2`) before admitting to training.

### 2.3 Spotify & Turkmen Songs (Critical Engineering Reality!)
- **Spotify Podcasts / Spoken Word:** Excellent if available — treat like YouTube podcasts (clean single/dual speaker talk).
- **Turkmen Songs (Aýdymlar):**
  - ⚠️ **Warning for TTS:** Using **sung vocals** (even after Demucs vocal extraction) directly in a **speaking TTS** training set degrades speaking prosody — the model starts "singing" sentences, stretching vowels unnaturally, and adding vibrato!
  - **Where Turkmen Songs ARE Useful:**
    1. **Text / Lyrics Corpus:** Great for Turkmen vocabulary, poetic meter, and rhyme/phoneme coverage (after filtering).
    2. **Singing Voice Synthesis (SVS) / Singing LoRA:** Keep separated song vocals in a **separate `singing/` bucket** (never mix raw into Stage 2 speaking TTS). If you ever want a singing mode or expressive humming/chanting tag, label it explicitly (`[singing]`).
    3. **Music-Robustness Pre-training / Spoken Intros:** Many Turkmen song uploads/podcasts have spoken intros/outros or poetry recitations (*goşgy*) without beat — extract *only* the non-musical spoken segments using VAD + pitch-variance/beat detection!

### 2.4 Radio, TV Archives & Public Audiobooks
- **Turkmen State Radio / TV archives & Online Audiobook Libraries:** Consistent studio microphones, standard literary pronunciation (*edebi dil*), ideal for **Stage 2 Studio Voice** construction (target 5–15 hours per hero voice).

---

## 3. Data Quality Gate (Lessons from KIRAAT & Antalia-1)

Every clip entering our **Golden TTS Corpus** must pass these automated gates:
1. **Format:** 24,000 Hz (or 16kHz upsampled only if source is clean; prefer native >=24kHz for Stage 2!), mono, 16-bit PCM WAV / FLAC.
2. **Duration:** `2.0s <= duration <= 15.0s` (Chatterbox max ~34s, F5-TTS ~15s optimal, Qwen3-TTS ~15–20s).
3. **Speech Ratio (Silero VAD):** Active speech >= 70% of clip; leading/trailing silence trimmed to 100–200ms.
4. **Acoustic Quality (DNSMOS P.835 / SNR):**
   - Stage 1 (Multi-speaker): `DNSMOS_OVRL >= 2.6`, `clipping_ratio < 0.001`, `SNR >= 15 dB`.
   - Stage 2 (Studio): `DNSMOS_OVRL >= 3.2`, `SNR >= 25 dB`, zero background music.
5. **Dual-ASR Transcript Agreement:**
   - Transcribe with `Pirnazar/whisper-large-v3-turbo-turkmen-ct2` AND `derkar00/whisper-small-turkmen-ct2`.
   - Keep clips where normalized CER between the two models is **<= 8%** (for unverified web audio) and speaking rate is **7–22 chars/sec**.
6. **Speaker Clustering (ECAPA-TDNN):**
   - Cluster clips per channel/source (cosine similarity threshold ~0.72) so `TurkmenSpeech` and YouTube clips get clean `speaker_id` tags, and filter out speakers with < 20 clean clips.
7. **Turkmen Text Normalization:**
   - Standardize Unicode NFC (`ä, ö, ü, ý, ň, ş, ç, ž`).
   - Expand numbers (`2026` -> `iki müň ýigrimi alty`), ordinals (`1-nji` -> `birinji`), percentages, dates, and common abbreviations (`mln`, `kg`, `km`, `m.`) into spoken Turkmen words **while keeping punctuation** (`. , ? ! :`) for natural TTS pauses!

---

## 4. Model Benchmark Protocol (Phase 1)

Before scaling to 100+ hours, run **all candidate models** on the exact same **5-hour clean single/few-speaker subset** + **200-sentence Turkmen Golden Eval Set** (target; the current implementation has 10 sentences, see `docs/BENCHMARK_RESULTS.md`):

### Candidate Models (Kaggle T4 x2 / P100 16GB Friendly)
1. **Baseline:** `facebook/mms-tts-tuk-script_latin` (zero-shot + fine-tuned VITS)
2. **Chatterbox Multilingual / Turbo (`0.5B / 350M`)** — LoRA (`r=32, alpha=64`) + `text_emb/text_head` adaptation (supports Turkish out of the box!).
3. **Qwen3-TTS (`0.6B` & `1.7B`)** — LoRA (`r=32`), 16-layer RVQ codec at 24 kHz, low-LR regime (`2e-6` to `5e-5` LoRA).
4. **F5-TTS (`~336M`)** — Flow-matching fine-tune (`batch_size=2..4`, `grad_accum=4`, `bf16/fp16`).
5. *(Optional High-VRAM Cloud / T4x2)* **Orpheus-TTS (`3B` SNAC + LoRA)** — if Kaggle/RunPod 24GB+ is used for Phase 2.

### Evaluation Metrics (`src/eval/benchmark_tts.py`)
- **Intelligibility (Round-trip ASR):** Generate audio -> transcribe with `Pirnazar/whisper-large-v3-turbo-turkmen-ct2` -> compute **CER%** and **WER%**. Target: `CER < 5%`.
- **Naturalness (Objective):** **DNSMOS P.835** (`SIG`, `BAK`, `OVRL`) + **UTMOS**. Target: `OVRL >= 3.2`.
- **Voice Cloning Fidelity:** **ECAPA-TDNN / WavLM-SV cosine similarity** between reference clip and synthesized clip. Target: `>= 0.85`.
- **Inference Speed:** **RTF (Real-Time Factor)** on Kaggle T4 & CPU.
- **Human Blind A/B Listening (MOS 1–5):** Native Turkmen speaker test across:
  1. Hard diacritics (`ä/a`, `ö/o`, `ü/u`, `ň/n`, `ý/y`, `ž/j`, `ş/s`, `ç/c`)
  2. Numbers, dates & currency (`1991-nji ýyl`, `45,5%`, `1200 TMT`)
  3. Questions & exclamations (`Siz nirä barýarsyňyz?`, `Berekella!`)
  4. Long-form paragraph rhythm (3–4 sentences)
  5. Conversational particles (`eken-ä`, `ýöne-de`, `hawa-da`)

---

## 5. Two-Stage Training Roadmap (Phase 2)

- **Stage 1: Multi-Speaker Turkmen Foundation**
  - Data: 40–80h cleaned & speaker-clustered (`TurkmenSpeech` clean subset + `Common Voice 27.0` + `derkar00/turkmen-conversational-speech` audited + curated YouTube podcasts/audiobooks).
  - Goal: Teach the winning model full Turkmen grapheme-to-phoneme mapping, speaker diversity, and conversational prosody.
- **Stage 2: Studio Hero Voices & Expressive Fine-Tuning**
  - Data: 5–15h ultra-clean studio/audiobook speech (1–5 hero voices, male & female, 24 kHz+).
  - Goal: Eliminate residual web-audio artifacts, lock in studio timbre, and unlock production-ready **Zero-Shot Cloning + Hero Voices** for `turkmen_voice`!
