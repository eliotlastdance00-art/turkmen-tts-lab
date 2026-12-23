import pytest

from src.eval.summary import SampleResult, summarize


def _sample(sid, source, char_err, char_len, word_err, word_len, rtf=1.0, sim=None, utmos=None):
    return SampleResult(
        sample_id=sid,
        category="c",
        source=source,
        input_text="t",
        reference="t",
        asr_transcript="t",
        char_errors=char_err,
        char_ref_len=char_len,
        word_errors=word_err,
        word_ref_len=word_len,
        audio_sec=1.0,
        synth_sec=rtf,
        sim=sim,
        utmos=utmos,
        wav_path="x.wav",
    )


def test_summary_reports_corpus_level_rates_per_source_and_overall():
    samples = [
        _sample("a", "golden", 1, 10, 1, 2),
        _sample("b", "cv", 0, 90, 0, 18),
    ]
    s = summarize("demo", samples, n_resamples=100)
    assert s["overall"]["cer_pct"] == pytest.approx(1.0)
    assert s["overall"]["wer_pct"] == pytest.approx(5.0)
    assert s["by_source"]["golden"]["cer_pct"] == pytest.approx(10.0)
    assert s["by_source"]["cv"]["n"] == 1
    low, high = s["overall"]["cer_ci95_pct"]
    assert low <= 1.0 <= high


def test_summary_keeps_legacy_utterance_mean_for_old_reports():
    samples = [_sample("a", "golden", 1, 10, 1, 2), _sample("b", "golden", 0, 90, 0, 18)]
    s = summarize("demo", samples, n_resamples=50)
    assert s["legacy_mean_cer_pct"] == pytest.approx(5.0)


def test_summary_rtf_median_and_optional_scores():
    samples = [
        _sample("a", "golden", 0, 5, 0, 1, rtf=10.0, sim=0.8, utmos=3.0),
        _sample("b", "golden", 0, 5, 0, 1, rtf=1.0, sim=0.6, utmos=None),
        _sample("c", "golden", 0, 5, 0, 1, rtf=1.0, sim=None, utmos=4.0),
    ]
    s = summarize("demo", samples, n_resamples=50)
    assert s["overall"]["rtf_median"] == pytest.approx(1.0)
    assert s["overall"]["sim_mean"] == pytest.approx(0.7)
    assert s["overall"]["utmos_mean"] == pytest.approx(3.5)


def test_summary_without_synthesis_has_no_rtf():
    sample = _sample("a", "cv", 1, 10, 1, 2)
    sample = sample.__class__(**{**sample.__dict__, "synth_sec": None})
    s = summarize("asr_floor", [sample], n_resamples=50)
    assert s["overall"]["rtf_median"] is None
