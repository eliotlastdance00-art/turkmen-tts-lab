import numpy as np
import pytest
from scipy.signal import resample_poly

from src.data.qc.bandwidth import bandwidth_class, effective_bandwidth_hz
from src.data.qc.dnsmos import DNSMOS_SR, INPUT_LENGTH_SEC, DnsmosP835
from src.data.qc.loudness import measure_lufs, normalize_lufs

SR = 24000


def _noise(seconds: float, sr: int = SR, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(int(seconds * sr)).astype(np.float32) * 0.1


# --- bandwidth -----------------------------------------------------------------

def test_full_band_noise_reaches_near_nyquist():
    assert effective_bandwidth_hz(_noise(2.0), SR) > 11000


def test_16k_audio_upsampled_to_24k_is_bandlimited():
    # resample_poly's anti-alias filter rolls off gradually above 8 kHz, so the exact
    # cutoff depends on the resampler; the class must still be "bandlimited".
    upsampled = resample_poly(_noise(2.0, sr=16000), 3, 2).astype(np.float32)
    bw = effective_bandwidth_hz(upsampled, SR)
    assert 7500 < bw < 9500
    assert bandwidth_class(bw) == "bandlimited"


def test_bandwidth_class_labels():
    assert bandwidth_class(11800.0) == "fullband"
    assert bandwidth_class(7900.0) == "bandlimited"


def test_silence_has_zero_bandwidth():
    assert effective_bandwidth_hz(np.zeros(SR, dtype=np.float32), SR) == 0.0


# --- loudness ------------------------------------------------------------------

def test_normalize_lufs_hits_target_on_quiet_clip():
    quiet = _noise(3.0) * 0.05
    out = normalize_lufs(quiet, SR, target_lufs=-23.0)
    assert measure_lufs(out, SR) == pytest.approx(-23.0, abs=0.5)


def test_normalize_lufs_never_clips():
    loud = _noise(3.0) * 8.0
    out = normalize_lufs(loud, SR, target_lufs=-10.0, peak_dbfs=-1.0)
    assert np.max(np.abs(out)) <= 10 ** (-1.0 / 20) + 1e-6


def test_lufs_of_too_short_clip_is_nan_and_clip_is_returned_unchanged():
    short = _noise(0.2)
    assert np.isnan(measure_lufs(short, SR))
    assert np.array_equal(normalize_lufs(short, SR), short)


# --- DNSMOS --------------------------------------------------------------------

class FakeSession:
    """Mimics onnxruntime.InferenceSession.run for sig_bak_ovr.onnx."""

    def __init__(self, raw=(3.0, 3.5, 2.8)):
        self.raw = raw
        self.input_lengths = []

    def run(self, _outputs, feeds):
        x = feeds["input_1"]
        assert x.dtype == np.float32 and x.shape[0] == 1
        self.input_lengths.append(x.shape[1])
        return [np.array([self.raw], dtype=np.float32)]


def test_dnsmos_applies_official_non_personalized_polyfit():
    session = FakeSession(raw=(3.0, 3.5, 2.8))
    scores = DnsmosP835(session).score(_noise(10.0, sr=DNSMOS_SR), DNSMOS_SR)
    # polynomials from microsoft/DNS-Challenge DNSMOS/dnsmos_local.py (is_personalized_MOS=False)
    assert scores["SIG"] == pytest.approx(np.poly1d([-0.08397278, 1.22083953, 0.0052439])(3.0))
    assert scores["BAK"] == pytest.approx(np.poly1d([-0.13166888, 1.60915514, -0.39604546])(3.5))
    assert scores["OVRL"] == pytest.approx(np.poly1d([-0.06766283, 1.11546468, 0.04602535])(2.8))


def test_dnsmos_short_clip_is_doubled_like_the_official_script():
    # official loop: `while len(audio) < len_samples: audio = np.append(audio, audio)`
    # 3 s -> 6 s -> 12 s, then floor(12) - 9.01 -> int 2, + 1 = 3 windows
    session = FakeSession()
    DnsmosP835(session).score(_noise(3.0, sr=DNSMOS_SR), DNSMOS_SR)
    assert session.input_lengths == [int(INPUT_LENGTH_SEC * DNSMOS_SR)] * 3


def test_dnsmos_long_clip_uses_one_second_hops_and_resamples():
    session = FakeSession()
    DnsmosP835(session).score(_noise(12.0, sr=SR), SR)  # 24 kHz input is resampled to 16 kHz
    assert len(session.input_lengths) == 3  # floor(12) - 9.01 -> 2.99 -> int 2, + 1
    assert set(session.input_lengths) == {int(INPUT_LENGTH_SEC * DNSMOS_SR)}


# --- per-clip report -----------------------------------------------------------

def test_clip_report_combines_all_metrics():
    from src.data.qc.clip_report import clip_report

    report = clip_report(_noise(3.0), SR, dnsmos=DnsmosP835(FakeSession()))
    assert report["duration_sec"] == pytest.approx(3.0)
    assert report["bandwidth_class"] == "fullband"
    assert np.isfinite(report["lufs"])
    assert set(report) >= {"snr_db", "clipping_ratio", "bandwidth_hz", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"}


def test_clip_report_without_dnsmos_leaves_scores_empty():
    from src.data.qc.clip_report import clip_report

    report = clip_report(_noise(1.0), SR)
    assert report["dnsmos_ovrl"] is None
