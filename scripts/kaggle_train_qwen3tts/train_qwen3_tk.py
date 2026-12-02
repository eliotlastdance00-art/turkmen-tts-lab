"""Kaggle GPU Fine-Tuning & Golden Eval for Qwen3-TTS-12Hz-0.6B-Base on Turkmen.

Patches upstream QwenLM/Qwen3-TTS `sft_12hz.py` for Kaggle T4/P100 compatibility:
- `attn_implementation="sdpa"` (no flash_attention_2 required)
- `mixed_precision="fp16"`, `torch_dtype=torch.float16` (T4/P100 safe)
- Local `snapshot_download` so `shutil.copytree(MODEL_PATH, ...)` succeeds
- Conservative learning rate `2e-6` (prevents catastrophic forgetting & EOS noise)

Trains on Tier A Studio Female Voice (`cv_229bf5ea`, 545 clips, native 32kHz -> 24kHz)
for fast, crystal-clear benchmarking against MMS-VITS & Chatterbox LoRA.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pandas as pd


def install_deps() -> None:
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)
    subprocess.run(["apt-get", "update", "-qq"], check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq", "sox", "libsox-dev"], check=False)
    pkgs = [
        "qwen-tts",
        "safetensors>=0.4.5",
        "soundfile",
        "librosa",
        "faster-whisper>=1.0.3",
        "jiwer>=3.0.4",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def prepare_qwen_jsonl(data_in: Path, ds_root: Path) -> tuple[Path, Path]:
    wav_tar = data_in / "tk_clean_wavs_24k.tar.gz"
    train_csv = data_in / "train.csv"
    assert wav_tar.exists(), f"Missing {wav_tar}"
    assert train_csv.exists(), f"Missing {train_csv}"

    ds_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(wav_tar, "r:gz") as tar:
        tar.extractall(ds_root)

    df = pd.read_csv(train_csv, sep="|")
    # Focus Qwen3 0.6B custom_voice benchmark on top Tier A studio speaker (500+ clips, native 32k->24k)
    top_spk = df[df["tier"] == "tierA_studio_32k"]["speaker_id"].value_counts().index[0]
    spk_df = df[df["speaker_id"] == top_spk].copy()
    ref_row = spk_df[(spk_df["duration_sec"] >= 5.0) & (spk_df["duration_sec"] <= 10.0)].sort_values("snr_db", ascending=False).iloc[0]
    ref_wav = ds_root / ref_row["audio_path"]

    jsonl_path = ds_root / "train_raw.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for _, row in spk_df.iterrows():
            wav_p = ds_root / row["audio_path"]
            txt = str(row["text"]).strip()
            if wav_p.exists() and txt:
                f.write(
                    json.dumps(
                        {"audio": str(wav_p), "text": txt, "ref_audio": str(ref_wav)},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print(f"Prepared {len(spk_df)} Tier A clips for speaker={top_spk} -> {jsonl_path}")
    return jsonl_path, ref_wav


def patch_sft_script(sft_path: Path) -> None:
    txt = sft_path.read_text(encoding="utf-8")
    txt = txt.replace('mixed_precision="bf16", log_with="tensorboard"', 'mixed_precision="fp16"')
    txt = txt.replace("torch_dtype=torch.bfloat16", "torch_dtype=torch.float16")
    txt = txt.replace('attn_implementation="flash_attention_2"', 'attn_implementation="sdpa"')
    sft_path.write_text(txt, encoding="utf-8")


def main() -> None:
    install_deps()

    tk_repo = Path("/tmp/turkmen-tts-lab")
    qwen_repo = Path("/tmp/Qwen3-TTS")
    for p in (tk_repo, qwen_repo):
        if p.exists():
            shutil.rmtree(p)

    subprocess.run(["git", "clone", "https://github.com/eliotlastdance00-art/turkmen-tts-lab.git", str(tk_repo)], check=True)
    subprocess.run(["git", "clone", "https://github.com/QwenLM/Qwen3-TTS.git", str(qwen_repo)], check=True)

    tar_matches = list(Path("/kaggle/input").rglob("tk_clean_wavs_24k.tar.gz"))
    if not tar_matches:
        raise FileNotFoundError("Could not find tk_clean_wavs_24k.tar.gz under /kaggle/input")
    data_in = tar_matches[0].parent
    print(f"Located prep corpus at: {data_in}")

    ds_root = Path("/tmp/qwen_dataset")
    raw_jsonl, _ = prepare_qwen_jsonl(data_in, ds_root)

    from huggingface_hub import snapshot_download

    base_dir = Path("/tmp/qwen3_0.6b_base")
    tok_dir = Path("/tmp/qwen3_tok_12hz")
    snapshot_download("Qwen/Qwen3-TTS-12Hz-0.6B-Base", local_dir=str(base_dir))
    snapshot_download("Qwen/Qwen3-TTS-Tokenizer-12Hz", local_dir=str(tok_dir))

    ft_dir = qwen_repo / "finetuning"
    patch_sft_script(ft_dir / "sft_12hz.py")

    codes_jsonl = ds_root / "train_with_codes.jsonl"
    out_model_dir = Path("/tmp/qwen3_tk_out")

    subprocess.run(
        [
            sys.executable,
            "prepare_data.py",
            "--device",
            "cuda:0",
            "--tokenizer_model_path",
            str(tok_dir),
            "--input_jsonl",
            str(raw_jsonl),
            "--output_jsonl",
            str(codes_jsonl),
        ],
        cwd=str(ft_dir),
        check=True,
    )

    subprocess.run(
        [
            sys.executable,
            "sft_12hz.py",
            "--init_model_path",
            str(base_dir),
            "--output_model_path",
            str(out_model_dir),
            "--train_jsonl",
            str(codes_jsonl),
            "--batch_size",
            "2",
            "--lr",
            "2e-6",
            "--num_epochs",
            "8",
            "--speaker_name",
            "turkmen_studio_f1",
        ],
        cwd=str(ft_dir),
        check=True,
    )

    # Evaluate final checkpoint on Golden Eval Set
    sys.path.insert(0, str(tk_repo))
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel
    from src.eval.benchmark_tts import run_benchmark

    ckpt = out_model_dir / "checkpoint-epoch-7"
    if not ckpt.exists():
        ckpts = sorted(out_model_dir.glob("checkpoint-epoch-*"))
        ckpt = ckpts[-1]

    tts = Qwen3TTSModel.from_pretrained(
        str(ckpt),
        device_map="cuda:0",
        dtype=torch.float16,
        attn_implementation="sdpa",
    )

    def synth_qwen(text: str, out_wav: Path) -> int:
        wavs, sr = tts.generate_custom_voice(
            text=text,
            speaker="turkmen_studio_f1",
            temperature=0.8,
            top_p=0.92,
        )
        sf.write(str(out_wav), wavs[0], sr)
        return int(sr)

    run_benchmark("qwen3_0.6b_sft_2e6", synth_qwen, Path("/kaggle/working/benchmark"), device="cuda")


if __name__ == "__main__":
    main()
