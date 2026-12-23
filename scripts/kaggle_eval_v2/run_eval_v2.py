"""Kaggle GPU kernel: Golden Eval v2 (Issue #10).

Inputs (mounted under /kaggle/input, found with rglob):
- `golden_eval_v2.csv` + `clips/*.mp3`  (private dataset built by `src/eval/build_eval_set.py`)
- `tk_clean_wavs_24k.tar.gz` + `train.csv` (kernel `tk-tts-data-prep-cpu`: Tier A val audio, voice prompt)
- `new_lang_adapter/adapter_config.json` (kernel `tk-tts-bench-chatterbox`: LoRA adapter)

Runs, sharing one ASR model:
1. ASR floor on real recordings (Common Voice test clips, Tier A val clips)
2. MMS-VITS on every eval sentence
3. Chatterbox LoRA 4ep on every eval sentence (+ speaker similarity to the voice prompt)
UTMOS is computed for all of them as an auxiliary signal.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

TK_REPO_URL = "https://github.com/eliotlastdance00-art/turkmen-tts-lab.git"
TK_REPO_REF = "main"
CB_REPO_URL = "https://github.com/gokhaneraslan/chatterbox-finetuning.git"
TK_REPO = Path("/tmp/turkmen-tts-lab")
CB_REPO = Path("/tmp/chatterbox-finetuning")
OUT_DIR = Path("/kaggle/working/eval_v2")


def find_one(name: str) -> Path:
    matches = list(Path("/kaggle/input").rglob(name))
    if not matches:
        raise FileNotFoundError(f"{name} not found under /kaggle/input")
    return matches[0]


def use_src_package(repo: Path, other: Path) -> None:
    """Both repos ship a top-level `src` package: make `repo` the one Python imports."""
    for mod in list(sys.modules):
        if mod == "src" or mod.startswith("src."):
            del sys.modules[mod]
    if str(other) in sys.path:
        sys.path.remove(str(other))
    sys.path.insert(0, str(repo))


def load_train_script():
    path = TK_REPO / "scripts" / "kaggle_train_chatterbox" / "train_chatterbox_tk.py"
    spec = importlib.util.spec_from_file_location("train_chatterbox_tk", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git_head(repo: Path) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()


def main() -> None:
    for p in (TK_REPO, CB_REPO):
        if p.exists():
            shutil.rmtree(p)
    subprocess.run(["git", "clone", "--branch", TK_REPO_REF, TK_REPO_URL, str(TK_REPO)], check=True)
    subprocess.run(["git", "clone", CB_REPO_URL, str(CB_REPO)], check=True)
    print(f"turkmen-tts-lab @ {git_head(TK_REPO)} | chatterbox-finetuning @ {git_head(CB_REPO)}")

    train_cb = load_train_script()
    train_cb.install_deps()

    eval_csv = find_one("golden_eval_v2.csv")
    data_in = find_one("tk_clean_wavs_24k.tar.gz").parent
    adapter_dir = find_one("adapter_config.json").parent
    ds_root = Path("/tmp/cb_dataset")
    ref_wav = train_cb.prepare_dataset(data_in, ds_root)  # extracts wavs/, picks the voice prompt

    use_src_package(TK_REPO, CB_REPO)
    from src.eval.asr import TurkmenASR
    from src.eval.benchmark_tts import run_asr_floor, run_benchmark, synthesize_mms_baseline
    from src.eval.eval_set import load_eval_set

    items = load_eval_set(eval_csv)
    asr = TurkmenASR(device="cuda")
    print(f"Eval items: {len(items)} | voice prompt: {ref_wav}")

    # 1. ASR floor on real recordings
    run_asr_floor([i for i in items if i.source == "cv"], eval_csv.parent, OUT_DIR, asr=asr, with_utmos=True, backend_name="asr_floor_cv")
    run_asr_floor([i for i in items if i.source == "tierA_val"], ds_root, OUT_DIR, asr=asr, with_utmos=True, backend_name="asr_floor_tierA_val")

    # 2. MMS-VITS baseline (single voice: no speaker similarity)
    run_benchmark("mms_baseline_v2", synthesize_mms_baseline, OUT_DIR, items=items, with_utmos=True, asr=asr)

    # 3. Chatterbox LoRA 4ep
    train_cb.patch_chatterbox_repo(CB_REPO, ds_root, ref_wav, Path("/tmp/cb_unused_out"))
    subprocess.run([sys.executable, "setup.py"], cwd=str(CB_REPO), check=True)
    use_src_package(CB_REPO, TK_REPO)
    import soundfile as sf
    import torch
    from peft import PeftModel
    from src.chatterbox_.models.t3.t3 import T3
    from src.chatterbox_.tts import ChatterboxTTS
    from src.model import resize_and_load_t3_weights

    base = ChatterboxTTS.from_local(str(CB_REPO / "pretrained_models"), device="cpu")
    t3_cfg = base.t3.hp
    t3_cfg.text_tokens_dict_size = 2454
    t3_cfg.use_cache = True
    new_t3 = resize_and_load_t3_weights(T3(hp=t3_cfg), base.t3.state_dict())
    base.t3 = PeftModel.from_pretrained(new_t3, str(adapter_dir), is_trainable=False).merge_and_unload()
    for part in (base.t3, base.s3gen, base.ve):
        part.to("cuda").eval()
    base.device = "cuda"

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

    use_src_package(TK_REPO, CB_REPO)
    from src.eval.benchmark_tts import run_benchmark as run_benchmark_cb

    run_benchmark_cb("chatterbox_lora_4ep_v2", synth_cb, OUT_DIR, items=items, sim_ref_wav=ref_wav, with_utmos=True, asr=asr)
    shutil.copy2(ref_wav, OUT_DIR / "voice_prompt.wav")
    shutil.copy2(eval_csv, OUT_DIR / "golden_eval_v2.csv")


if __name__ == "__main__":
    main()
