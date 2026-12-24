import numpy as np
import pytest

from src.data.corpus_v2 import centroid_similarity, corpus_report, inter_cer, manifest_v2_row, narrator_for, selection_table


def test_centroid_similarity_flags_the_odd_voice_in_each_source():
    rng = np.random.default_rng(0)
    narrator = rng.standard_normal(16)
    other = rng.standard_normal(16)
    clips = [("a1", "book_a", narrator + 0.05 * rng.standard_normal(16)) for _ in range(1)]
    clips += [(f"a{i}", "book_a", narrator + 0.05 * rng.standard_normal(16)) for i in range(2, 9)]
    clips += [("a_intro", "book_a", other)]
    clips += [(f"b{i}", "book_b", other + 0.05 * rng.standard_normal(16)) for i in range(5)]

    sims = centroid_similarity(clips)
    assert set(sims) == {c[0] for c in clips}
    narrator_sims = [sims[f"a{i}"] for i in range(2, 9)]
    assert min(narrator_sims) > 0.9
    assert sims["a_intro"] < 0.5
    # book_b has its own centroid, so the same "other" voice is the norm there
    assert min(sims[f"b{i}"] for i in range(5)) > 0.9


def test_centroid_similarity_single_clip_source_is_one():
    assert centroid_similarity([("x", "solo", np.ones(4))]) == {"x": pytest.approx(1.0)}


def _row(dur, inter, dnsmos, band, sim=0.95):
    return {"duration_sec": dur, "inter_cer": inter, "dnsmos_ovrl": dnsmos, "bandwidth_class": band, "spk_centroid_sim": sim}


def test_selection_table_reports_hours_for_each_filter_combination():
    rows = [
        _row(3600, 0.05, 3.3, "fullband"),
        _row(3600, 0.10, 3.3, "fullband"),
        _row(3600, 0.05, 2.5, "fullband"),
        _row(3600, 0.05, 3.3, "bandlimited"),
        _row(3600, 0.05, 3.3, "fullband", sim=0.4),
    ]
    table = selection_table(rows, inter_thresholds=[0.08, 0.12], dnsmos_min=[None, 3.0], min_spk_sim=0.8)
    by_key = {(r["inter_max"], r["dnsmos_min"]): r for r in table}

    assert by_key[(0.08, None)]["hours"] == pytest.approx(2.0)  # rows 1 and 3
    assert by_key[(0.12, None)]["hours"] == pytest.approx(3.0)  # + row 2
    assert by_key[(0.12, 3.0)]["hours"] == pytest.approx(2.0)  # row 3 fails DNSMOS
    assert by_key[(0.08, 3.0)]["clips"] == 1
    assert all(r["total_hours"] == pytest.approx(5.0) for r in table)


def test_selection_table_treats_missing_scores_as_failing():
    rows = [_row(3600, None, 3.3, "fullband"), _row(3600, 0.05, None, "fullband")]
    table = selection_table(rows, inter_thresholds=[0.5], dnsmos_min=[3.0], min_spk_sim=0.0)
    assert table[0]["hours"] == 0.0


def test_narrator_for_known_and_unknown_videos():
    assert narrator_for("youtube_xmdHL11xHdw.wav") == "spk_setdar_abdyyew"
    assert narrator_for("youtube_7G-MGumfkH0.wav") == "spk_batyr_caryyew"
    assert narrator_for("youtube_4TWzU5WhM0w.wav") == "spk_yt_4TWzU5WhM0w"


def test_inter_cer_is_none_without_primary_text():
    assert inter_cer("", "salam") is None
    assert inter_cer("salam", "salam") == 0.0
    assert inter_cer("salam", "") == 1.0


def test_manifest_v2_row_merges_fields():
    v1 = {"clip_id": "c1", "audio_path": "wavs/c1.wav", "source_file": "youtube_HInl3M-fBnQ.wav", "passed_qc": True, "reject_reason": None}
    qc = {"duration_sec": 2.0, "snr_db": 30.0, "bandwidth_class": "fullband", "dnsmos_ovrl": 3.2}
    row = manifest_v2_row(v1, qc, "Salam, dünýä!", "salam dünýä", "salam dünyä", True)
    assert row["speaker_id"] == "spk_setdar_abdyyew"
    assert row["v1_passed_qc"] is True and row["v1_reject_reason"] == ""
    assert row["dnsmos_ovrl"] == 3.2
    assert row["inter_cer"] == pytest.approx(1 / 11, abs=1e-4)
    assert row["chars_per_sec"] == pytest.approx(5.5)
    assert row["spk_centroid_sim"] is None


def test_corpus_report_groups_by_speaker():
    def full_row(spk, dur, band, ovrl, text="salam"):
        return {"speaker_id": spk, "duration_sec": dur, "bandwidth_class": band, "bandwidth_hz": 12000.0,
                "dnsmos_ovrl": ovrl, "inter_cer": 0.05, "spk_centroid_sim": 0.95,
                "text_asr_primary": text, "turkmen_letters_only": True}
    rows = [full_row("a", 1800, "fullband", 3.1), full_row("a", 1800, "bandlimited", None), full_row("b", 3600, "fullband", 3.4, text="")]
    rep = corpus_report(rows, [0.1], [None, 3.0], [0.0])
    assert rep["audio_hours"] == 2.0
    assert rep["hours_by_speaker"] == {"a": 1.0, "b": 1.0}
    assert rep["fullband_fraction_by_speaker"] == {"a": 0.5, "b": 1.0}
    assert rep["distributions_by_speaker"]["dnsmos_ovrl"]["a"]["n"] == 1
    assert rep["distributions_by_speaker"]["lufs"]["a"] is None
    assert rep["empty_primary"] == 1
    grid = rep["selection"]["fullband=False"]["spk_sim>=0.0"]
    assert [g["hours"] for g in grid] == [2.0, 1.5]  # DNSMOS>=3.0 drops the row without a score
