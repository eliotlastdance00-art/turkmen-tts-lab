"""End-to-end test of the benchmark loop with a fake TTS and a fake ASR (needs soundfile + scipy)."""

import json

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
pytest.importorskip("scipy")

from src.eval.benchmark_tts import run_asr_floor, run_benchmark  # noqa: E402
from src.eval.eval_set import EvalItem  # noqa: E402


class EchoASR:
    """Returns a fixed transcript per call so the expected CER is known."""

    def __init__(self, transcripts):
        self._transcripts = iter(transcripts)

    def transcribe(self, audio_16k):
        assert audio_16k.dtype == np.float32
        return next(self._transcripts)


def _fake_synth(text, out_wav):
    sf.write(str(out_wav), np.zeros(24000, dtype=np.float32), 24000)
    return 24000


def test_run_benchmark_scores_each_item_and_writes_report(tmp_path):
    items = [EvalItem("a", "c", "änew"), EvalItem("b", "c", "salam dost", source="cv")]
    asr = EchoASR(["änem", "salam dost"])
    summary = run_benchmark("fake", _fake_synth, tmp_path, items=items, asr=asr, warmup=True)

    assert summary["overall"]["n"] == 2
    assert summary["by_source"]["golden"]["cer_pct"] == pytest.approx(25.0)
    assert summary["by_source"]["cv"]["cer_pct"] == pytest.approx(0.0)
    assert summary["overall"]["rtf_median"] is not None
    saved = json.loads((tmp_path / "fake" / "benchmark_report.json").read_text(encoding="utf-8"))
    assert [s["sample_id"] for s in saved["samples"]] == ["a", "b"]


def test_run_asr_floor_skips_items_without_recordings(tmp_path):
    (tmp_path / "clips").mkdir()
    sf.write(str(tmp_path / "clips" / "x.wav"), np.zeros(16000, dtype=np.float32), 16000)
    items = [EvalItem("x", "cv_read", "bir iki", ref_audio="clips/x.wav", source="cv"), EvalItem("tk_01", "c", "salam")]
    summary = run_asr_floor(items, tmp_path, tmp_path / "out", asr=EchoASR(["bir"]))
    assert summary["overall"]["n"] == 1
    assert summary["overall"]["wer_pct"] == pytest.approx(50.0)
    assert summary["overall"]["rtf_median"] is None
