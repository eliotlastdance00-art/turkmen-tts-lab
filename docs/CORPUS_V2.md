# Corpus v2 (Issue #11)

Goal: a clean, verified Turkmen TTS corpus where every clip carries bandwidth, loudness, DNSMOS, ASR-agreement and speaker fields. Steps: 11a QC metrics (PR #15), 11b ASR calibration (this page), 11c YouTube audiobooks, 11d Tier B + stats + license review.

## Facts found so far
- **Tier A is Common Voice, not studio audio.** `derkar00/turkmen-tts-clean` has the Common Voice schema (`client_id`, `sentence_id`, `up_votes`, `locale`) and declares 16 kHz audio.
- **Corpus v1 is band-limited to ~8 kHz.** The Chatterbox voice prompt (Tier A) and all 10 Chatterbox LoRA eval outputs show a sharp spectral cliff at 7.5–8 kHz (−30 to −60 dB vs the 4–7.5 kHz band), although the files are 24 kHz.
- **The only likely full-band source is the 16.15 h YouTube audiobook corpus** (two main narrators: 13.5 h and 2.6 h). Its bandwidth is not measured yet (11c).

## 11b: dual-ASR agreement calibration
Kaggle kernel `eliotalderson00/tk-tts-asr-calibration` v2 (616 s GPU). Raw report: `docs/results/asr_calibration_11b.json`.

Clips with a human transcript: 724 Tier A + 117 Common Voice 17.0 test = **841 clips, 1.274 h**. All are read Common Voice speech, not audiobooks.

### ASR error against the human transcript (corpus CER)
| ASR | Training data | All | Tier A | CV test | Time for 1.274 h |
|---|---|---|---|---|---|
| `Pirnazar/whisper-large-v3-turbo-turkmen-ct2` (primary) | mamed0v/TurkmenSpeech | 9.40% | 9.63% | 8.04% | 316.5 s |
| `Pirnazar/mms-1b-turkmen` (`mms_ft`) | mamed0v/TurkmenSpeech | **8.16%** | 8.24% | 7.70% | 56.8 s |
| `facebook/mms-1b-all` + `tuk-script_latin` (`mms_base`) | MMS data | 9.93% | 9.99% | 9.56% | 196.4 s |

### What each agreement threshold buys
Keep a clip if `CER(primary → second) ≤ t`. "Label CER" = real error of the primary transcript on the kept clips. "Bad rejected" = share of clips with primary CER > 10% that the filter drops.

| t | kept (mms_ft) | label CER | bad rejected | kept (mms_base) | label CER | bad rejected |
|---|---|---|---|---|---|---|
| 0.04 | 20.5% | 4.11% | 96.6% | 13.4% | 3.87% | 96.6% |
| 0.06 | 33.2% | 4.98% | 92.2% | 23.8% | 4.61% | 94.8% |
| 0.08 | 46.7% | 5.99% | 82.2% | 35.6% | 5.50% | 89.1% |
| 0.10 | 61.2% | 6.92% | 67.8% | 48.5% | 6.40% | 78.7% |
| 0.12 | 73.0% | 7.43% | 52.6% | 60.8% | 7.11% | 64.7% |
| 0.15 | 83.9% | 8.18% | 32.8% | 74.6% | 7.79% | 46.6% |
| none | 100% | 9.40% | 0% | 100% | 9.40% | 0% |

### Reading
1. **At the same kept fraction, the `mms_ft` pair gives slightly lower label error** (e.g. ~47% kept: 5.99% vs 6.40%; ~61%: 6.92% vs 7.11%; ~74%: 7.43% vs 7.79%), even though it shares training data with the primary. The gaps are small and have no confidence interval (per-clip transcripts were not downloaded).
2. **The old gate `inter_asr_cer ≤ 0.12`** (with `mms_ft`) keeps 73% and lowers label CER from 9.40% to 7.43%, but lets about half of the bad labels through.
3. **No threshold gives clean labels and much data**: label CER stays ≥ 4% unless fewer than ~20% of clips are kept.
4. `mms_ft` alone has lower CER than the primary (8.16% vs 9.40%) but outputs no punctuation; using it as the label source is not tested here.
5. Measured ASR speed gives the 11c GPU estimate: primary + `mms_ft` ≈ 373 s per 1.274 h of audio → about 1.3 h for the 16.15 h audiobook corpus, plus setup.

Caveat: thresholds are calibrated on volunteer read speech; audiobook audio may shift them in either direction (not measured).

## 11c: YouTube audiobook manifest v2

Kernel `scripts/kaggle_yt_corpus_v2/` (input: `tk-tts-yt-audiobooks-cpu` output). Status: **Pending** (not run).

Per clip, nothing dropped:
- primary ASR (Whisper) + second ASR `Pirnazar/mms-1b-turkmen` (chosen in 11b) → `inter_cer`
- `clip_report` QC: SNR, clipping, effective bandwidth, LUFS, DNSMOS P.835
- `speaker_id` from the narrator comments in `configs/turkmen_youtube_sources.txt`
- `spk_centroid_sim`: WavLM-SV x-vector similarity to the mean voice of the same audiobook (flags intros, music, second readers)

`report.json` gives hours per narrator, bandwidth / DNSMOS / `inter_cer` distributions, and hours left for each filter combination (`inter_cer` 0.06–0.15 × DNSMOS OVRL none / 3.0 / 3.2 × speaker similarity 0 / 0.8 / 0.9 × fullband yes/no). Stage thresholds are picked after reading it. The speaker similarity levels are an exploratory grid, not calibrated values.

The superseded `scripts/kaggle_yt_asr/` (never run) was removed: it loaded `facebook/mms-1b-all` with `target_lang="tuk"`; the MMS Turkmen adapter code is `tuk-script_latin`.
