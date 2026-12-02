"""Kaggle GPU LoRA Fine-Tuning & Golden Evaluation for Chatterbox Standard (0.5B) on Turkmen.

Attaches `eliotalderson00/tk-tts-data-prep-cpu` output (`/kaggle/input/tk-tts-data-prep-cpu/`),
extracts 24 kHz WAVs, prepares LJSpeech format, runs Chatterbox LoRA (`r=32, alpha=64`) with
fp16=True (Kaggle T4/P100 safe), and evaluates the fine-tuned model on the 10-sentence
Turkmen Golden Eval Suite (`src/eval/benchmark_tts.py`).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pandas as pd


def install_deps() -> None:
    # Remove Kaggle's older torchao (0.10.0) that conflicts with modern peft's dispatch_torchao check
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)
    # Keep Kaggle's native CUDA torch/torchaudio/transformers and modern peft (>=0.18 matches transformers 5.x)
    pkgs = [
        "peft>=0.18.0",
        "conformer>=0.3.2",
        "diffusers>=0.29.0",
        "resemble-perth>=1.0.1",
        "s3tokenizer>=0.1.7",
        "omegaconf>=2.3.0",
        "pyloudnorm>=0.1.1",
        "silero-vad>=5.1.2",
        "faster-whisper>=1.0.3",
        "jiwer>=3.0.4",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def prepare_dataset(data_in: Path, ds_root: Path) -> Path:
    wav_tar = data_in / "tk_clean_wavs_24k.tar.gz"
    train_csv = data_in / "train.csv"
    assert wav_tar.exists(), f"Missing {wav_tar}"
    assert train_csv.exists(), f"Missing {train_csv}"

    ds_root.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {wav_tar} -> {ds_root} ...")
    with tarfile.open(wav_tar, "r:gz") as tar:
        tar.extractall(ds_root)

    df = pd.read_csv(train_csv, sep="|")
    # Pick cleanest 6-10s Tier A studio clip as reference audio prompt
    ref_candidates = df[(df["tier"] == "tierA_studio_32k") & (df["duration_sec"] >= 6.0) & (df["duration_sec"] <= 10.0)]
    if ref_candidates.empty:
        ref_candidates = df[(df["duration_sec"] >= 6.0) & (df["duration_sec"] <= 10.0)]
    ref_row = ref_candidates.sort_values("snr_db", ascending=False).iloc[0]
    ref_wav = ds_root / ref_row["audio_path"]
    print(f"Selected golden reference prompt: {ref_wav} (dur={ref_row['duration_sec']}s, snr={ref_row['snr_db']}dB)")

    # Write LJSpeech headerless CSV expected by chatterbox-finetuning: filename|raw_text|norm_text
    lj_lines = []
    for _, row in df.iterrows():
        fname = Path(str(row["audio_path"])).name
        txt = str(row["text"]).replace("|", " ").strip()
        if txt:
            lj_lines.append(f"{fname}|{txt}|{txt}")

    lj_csv = ds_root / "ljspeech_metadata.csv"
    lj_csv.write_text("\n".join(lj_lines), encoding="utf-8")
    print(f"Wrote {len(lj_lines)} LJSpeech rows -> {lj_csv}")
    return ref_wav


def patch_chatterbox_repo(cb_dir: Path, ds_root: Path, ref_wav: Path, out_dir: Path) -> None:
    cfg_path = cb_dir / "src" / "config.py"
    cfg_code = f'''from dataclasses import dataclass, field
from typing import List

@dataclass
class TrainConfig:
    is_turbo: bool = False
    is_nano: bool = False
    extend_vocab: bool = False
    is_lora: bool = True

    model_dir: str = "{cb_dir / 'pretrained_models'}"
    metadata_path: str = "{ds_root / 'ljspeech_metadata.csv'}"
    csv_path: str = "{ds_root / 'ljspeech_metadata.csv'}"
    wav_dir: str = "{ds_root / 'wavs'}"
    preprocessed_dir: str = "{ds_root / 'preprocessed'}"
    output_dir: str = "{out_dir}"

    is_inference: bool = False
    inference_prompt_path: str = "{ref_wav}"
    inference_test_text: str = "Änew şäheriniň täze öýleri örän owadan we ýagty görünýär."

    ljspeech: bool = True
    json_format: bool = False
    preprocess: bool = True

    lora_r: int = 32
    lora_alpha: int = 64
    turbo_lora_target_modules: List[str] = field(default_factory=lambda: ["c_attn", "c_proj", "c_fc", "spkr_enc"])
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "spkr_enc"])
    lora_modules_to_save: List[str] = field(default_factory=lambda: ["text_emb", "text_head"])

    new_vocab_size: int = 2454

    batch_size: int = 2
    grad_accum: int = 8
    learning_rate: float = 1e-4
    num_epochs: int = 4
    save_steps: int = 400
    logging_steps: int = 50
    save_total_limit: int = 2
    dataloader_num_workers: int = 2

    start_text_token: int = 255
    stop_text_token: int = 0
    max_text_len: int = 256
    max_speech_len: int = 850
    prompt_duration: float = 3.0

    @property
    def full_ft_filename(self):
        return "t3_finetuned.safetensors"

    @property
    def merged_filename(self):
        return "t3_finetuned_merged.safetensors"
'''
    cfg_path.write_text(cfg_code, encoding="utf-8")

    # Patch train.py for Kaggle T4/P100 + transformers 5.x compatibility
    train_py = cb_dir / "train.py"
    txt = train_py.read_text(encoding="utf-8")
    txt = txt.replace('report_to=["tensorboard"]', "report_to=[]")
    txt = txt.replace("fp16=False,\n        bf16=True,", "fp16=True,\n        bf16=False,")
    txt = txt.replace("gradient_checkpointing=True,", "gradient_checkpointing=False,")
    train_py.write_text(txt, encoding="utf-8")

    # Patch ChatterboxTrainerWrapper.gradient_checkpointing_enable to accept transformers 5.x kwargs
    model_py = cb_dir / "src" / "model.py"
    mtxt = model_py.read_text(encoding="utf-8")
    mtxt = mtxt.replace(
        "def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):",
        "def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None, **kwargs):",
    )
    model_py.write_text(mtxt, encoding="utf-8")


def main() -> None:
    install_deps()

    tk_repo = Path("/tmp/turkmen-tts-lab")
    cb_repo = Path("/tmp/chatterbox-finetuning")
    for p in (tk_repo, cb_repo):
        if p.exists():
            shutil.rmtree(p)

    subprocess.run(["git", "clone", "https://github.com/eliotlastdance00-art/turkmen-tts-lab.git", str(tk_repo)], check=True)
    subprocess.run(["git", "clone", "https://github.com/gokhaneraslan/chatterbox-finetuning.git", str(cb_repo)], check=True)

    # Locate mounted prep output dynamically (/kaggle/input/notebooks/... or /kaggle/input/...)
    tar_matches = list(Path("/kaggle/input").rglob("tk_clean_wavs_24k.tar.gz"))
    if not tar_matches:
        raise FileNotFoundError(f"Could not find tk_clean_wavs_24k.tar.gz under /kaggle/input: {list(Path('/kaggle/input').rglob('*'))[:20]}")
    data_in = tar_matches[0].parent
    print(f"Located prep corpus at: {data_in}")

    ds_root = Path("/tmp/cb_dataset")
    out_dir = Path("/kaggle/working/chatterbox_tk_out")
    ref_wav = prepare_dataset(data_in, ds_root)
    patch_chatterbox_repo(cb_repo, ds_root, ref_wav, out_dir)

    print("Downloading Chatterbox pretrained weights...")
    subprocess.run([sys.executable, "setup.py"], cwd=str(cb_repo), check=True)

    print("Starting Chatterbox LoRA fine-tuning on Turkmen...")
    subprocess.run([sys.executable, "train.py"], cwd=str(cb_repo), check=True)

    # Run Golden Eval Suite on the fine-tuned LoRA adapter
    sys.path.insert(0, str(cb_repo))
    import soundfile as sf
    import torch
    from peft import PeftModel
    from src.chatterbox_.models.t3.t3 import T3
    from src.chatterbox_.tts import ChatterboxTTS
    from src.model import resize_and_load_t3_weights

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = ChatterboxTTS.from_local(str(cb_repo / "pretrained_models"), device="cpu")
    t3_cfg = base.t3.hp
    t3_cfg.text_tokens_dict_size = 2454
    t3_cfg.use_cache = True
    new_t3 = resize_and_load_t3_weights(T3(hp=t3_cfg), base.t3.state_dict())
    base.t3 = PeftModel.from_pretrained(new_t3, str(out_dir / "new_lang_adapter"), is_trainable=False).merge_and_unload()
    base.t3.to(device).eval()
    base.s3gen.to(device).eval()
    base.ve.to(device).eval()
    base.device = device

    # Clear cb_repo's `src` package from sys.modules so tk_repo's `src.eval` imports cleanly
    for mod_name in list(sys.modules):
        if mod_name == "src" or mod_name.startswith("src."):
            del sys.modules[mod_name]
    if str(cb_repo) in sys.path:
        sys.path.remove(str(cb_repo))
    sys.path.insert(0, str(tk_repo))
    from src.eval.benchmark_tts import run_benchmark

    def synth_cb(text: str, out_wav: Path) -> int:
        wav_t = base.generate(
            text=text,
            audio_prompt_path=str(ref_wav),
            temperature=0.8,
            exaggeration=0.55,
            cfg_weight=0.6,
            repetition_penalty=1.3,
        )
        if isinstance(wav_t, tuple):
            wav_t = wav_t[0]
        sf.write(str(out_wav), wav_t.squeeze().cpu().numpy(), base.sr)
        return int(base.sr)

    run_benchmark("chatterbox_lora_4ep", synth_cb, Path("/kaggle/working/benchmark"), device=device)


if __name__ == "__main__":
    main()
