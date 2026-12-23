import pytest

from src.data.asr_agreement import ClipTranscripts, score_clip, threshold_table


def test_score_clip_measures_label_error_and_inter_asr_disagreement():
    clip = ClipTranscripts("c1", "tierA", reference="salam dost", primary="salam dost", secondary="salam dos")
    row = score_clip(clip)
    assert row["primary_cer"] == pytest.approx(0.0)
    assert row["secondary_cer"] == pytest.approx(1 / 10)
    assert row["inter_cer"] == pytest.approx(1 / 10)  # secondary vs primary


def test_score_clip_handles_empty_hypotheses():
    row = score_clip(ClipTranscripts("c2", "cv", reference="bir iki", primary="", secondary=""))
    assert row["primary_cer"] == pytest.approx(1.0)
    assert row["inter_cer"] == pytest.approx(1.0)  # nothing to agree on


def _row(primary_cer, inter_cer, ref_len=100):
    return {"primary_cer": primary_cer, "inter_cer": inter_cer, "ref_len": ref_len}


def test_threshold_table_reports_keep_rate_label_error_and_bad_recall():
    rows = [_row(0.02, 0.03), _row(0.04, 0.05), _row(0.30, 0.40), _row(0.25, 0.08)]
    table = {r["threshold"]: r for r in threshold_table(rows, thresholds=[0.06, 0.10], bad_cer=0.15)}

    t6 = table[0.06]
    assert t6["kept_fraction"] == pytest.approx(0.5)
    assert t6["kept_label_cer"] == pytest.approx(0.03)  # (2 + 4) / 200
    assert t6["bad_rejected"] == pytest.approx(1.0)  # both bad clips dropped

    t10 = table[0.10]
    assert t10["kept_fraction"] == pytest.approx(0.75)
    assert t10["bad_rejected"] == pytest.approx(0.5)  # the 0.25 clip slips through


def test_threshold_table_with_no_bad_clips_reports_none_for_recall():
    table = threshold_table([_row(0.01, 0.02)], thresholds=[0.05], bad_cer=0.15)
    assert table[0]["bad_rejected"] is None
