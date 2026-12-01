"""Kaggle GPU Fine-Tuning & Golden Eval for F5-TTS (F5TTS_v1_Base) on Turkmen.

Uses `SWivid/F5-TTS` pretrained `Emilia_ZH_EN_pinyin` vocabulary — verified to already
contain all 30 Turkmen lowercase graphemes (`ä, ç, ň, ö, ş, ü, ý, ž`) plus punctuation!
Attaches `eliotalderson00/tk-tts-data-prep-cpu` 24 kHz corpus, prepares Arrow dataset via
`prepare_csv_wavs.py`, fine-tunes `F5TTS_v1_Base`, and runs the 10-sentence Golden Eval Suite
using a clean 6-10s Tier A studio reference prompt + exact transcript.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pandas as pd


def install_deps() -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/SWivid/F5-TTS.git", "faster-whisper>=1.0.3", "jiwer>=3.0.4"], check=True)


def main() -> None:
    install_deps()

    tk_repo = Path("/tmp/turkmen-tts-lab")
    f5_repo = Path("/tmp/F5-TTS")
    for p in (tk_repo, f5_repo):
        if p.exists():
            shutil.rmtree(p)

    subprocess.run(["git", "clone", "https://github.com/eliotlastdance00-art/turkmen-tts-lab.git", str(tk_repo)], check=True)
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/SWivid/F5-TTS.git", str(f5_repo)], check=True)

    tar_matches = list(Path("/kaggle/input").rglob("tk_clean_wavs_24k.tar.gz"))
    if not tar_matches:
        raise FileNotFoundError("Could not find tk_clean_wavs_24k.tar.gz under /kaggle/input")
    data_in = tar_matches[0].parent

    ds_root = Path("/tmp/f5_raw")
    ds_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(data_in / "tk_clean_wavs_24k.tar.gz", "r:gz") as tar:
        tar.extractall(ds_root)

    df = pd.read_csv(data_in / "train.csv", sep="|")
    ref_candidates = df[(df["tier"] == "tierA_studio_32k") & (df["duration_sec"] >= 6.0) & (df["duration_sec"] <= 10.0)]
    if ref_candidates.empty:
        ref_candidates = df[(df["duration_sec"] >= 6.0) & (df["duration_sec"] <= 10.0)]
    ref_row = ref_candidates.sort_values("snr_db", ascending=False).iloc[0]
    ref_wav = str(ds_root / ref_row["audio_path"])
    ref_text = str(ref_row["text"]).replace("Ň", "ň").strip()

    csv_path = ds_root / "f5_metadata.csv"
    rows = []
    for _, row in df.iterrows():
        wav_p = ds_root / row["audio_path"]
        # Emilia vocab has lowercase 'ň' (missing uppercase 'Ň')
        txt = str(row["text"]).replace("|", " ").replace("Ň", "ň").strip()
        if wav_p.exists() and txt:
            rows.append({"audio_file": str(wav_p.resolve()), "text": txt})
    pd.DataFrame(rows).to_csv(csv_path, sep="|", index=False)
    print(f"Wrote {len(rows)} rows to {csv_path}")

    dataset_name = "tk_clean_24k"
    prep_out = f5_repo / "data" / f"{dataset_name}_pinyin"
    subprocess.run(
        [sys.executable, "src/f5_tts/train/datasets/prepare_csv_wavs.py", str(csv_path), str(prep_out)],
        cwd=str(f5_repo),
        check=True,
    )

    subprocess.run(
        [
            sys.executable,
            "src/f5_tts/train/finetune_cli.py",
            "--exp_name",
            "F5TTS_v1_Base",
            "--dataset_name",
            dataset_name,
            "--finetune",
            "--tokenizer",
            "pinyin",
            "--learning_rate",
            "1e-5",
            "--batch_size_per_gpu",
            "2400",
            "--batch_size_type",
            "frame",
            "--max_samples",
            "32",
            "--grad_accumulation_steps",
            "2",
            "--epochs",
            "8",
            "--num_warmup_updates",
            "100",
            "--save_per_updates",
            "1000",
            "--last_per_updates",
            "500",
            "--keep_last_n_checkpoints",
            "1",
        ],
        cwd=str(f5_repo),
        check=True,
    )

    # Evaluate latest checkpoint on Golden Eval Set
    ckpt_dir = f5_repo / "ckpts" / dataset_name
    ckpts = sorted(ckpt_dir.glob("model_*.pt"), key=lambda p: p.stat().st_mtime)
    ckpt_file = str(ckpts[-1]) if ckpts else str(ckpt_dir / "model_last.pt")
    vocab_file = str(prep_out / "vocab.txt")

    sys.path.insert(0, str(tk_repo))
    from f5_tts.api import F5TTS
    from src.eval.benchmark_tts import run_benchmark

    f5 = F5TTS(model="F5TTS_v1_Base", ckpt_file=ckpt_file, vocab_file=vocab_file)

    def synth_f5(text: str, out_wav: Path) -> int:
        # Ensure clean trailing pause and no missing uppercase Ň
        clean_txt = text.replace("Ň", "ň").strip()
        _, sr, _ = f5.infer(
            ref_file=ref_wav,
            ref_text=ref_text,
            gen_text=clean_txt,
            nfe_step=32,
            cfg_strength=2.0,
            sway_sampling_coef=-1.0,
            file_wave=str(out_wav),
        )
        return int(sr)

    run_benchmark("f5tts_v1_base_ft", synth_f5, Path("/kaggle/working/benchmark"), device="cuda")


if __name__ == "__main__":
    main()
