import math

import pytest

from src.eval.metrics import (
    EditCounts,
    bootstrap_ci,
    corpus_rate,
    rtf_summary,
    utterance_edit_counts,
)


def test_identical_strings_have_zero_errors():
    chars, words = utterance_edit_counts("salam dünýä", "salam dünýä")
    assert chars == EditCounts(errors=0, ref_len=len("salam dünýä"))
    assert words == EditCounts(errors=0, ref_len=2)


def test_one_substitution_counts_one_char_and_one_word():
    chars, words = utterance_edit_counts("änew", "änem")
    assert chars == EditCounts(errors=1, ref_len=4)
    assert words == EditCounts(errors=1, ref_len=1)


def test_empty_hypothesis_counts_every_reference_unit_as_error():
    chars, words = utterance_edit_counts("bir iki", "")
    assert chars == EditCounts(errors=len("bir iki"), ref_len=len("bir iki"))
    assert words == EditCounts(errors=2, ref_len=2)


def test_corpus_rate_weights_by_reference_length_not_by_utterance():
    # short utterance with 100% error, long one with 0% error
    counts = [EditCounts(errors=2, ref_len=2), EditCounts(errors=0, ref_len=98)]
    assert corpus_rate(counts) == pytest.approx(0.02)


def test_corpus_rate_of_empty_list_is_nan():
    assert math.isnan(corpus_rate([]))


def test_bootstrap_ci_brackets_point_estimate_and_is_deterministic():
    counts = [EditCounts(errors=e, ref_len=50) for e in [1, 2, 3, 4, 5, 0, 2, 3, 1, 4]]
    low, high = bootstrap_ci(counts, n_resamples=500, seed=0)
    point = corpus_rate(counts)
    assert low <= point <= high
    assert (low, high) == bootstrap_ci(counts, n_resamples=500, seed=0)


def test_bootstrap_ci_collapses_when_all_utterances_are_equal():
    counts = [EditCounts(errors=1, ref_len=10)] * 8
    low, high = bootstrap_ci(counts, n_resamples=200, seed=1)
    assert low == pytest.approx(0.1)
    assert high == pytest.approx(0.1)


def test_rtf_summary_median_resists_warmup_outlier():
    synth = [67.7, 0.2, 0.2, 0.2, 0.2]
    audio = [5.0, 5.0, 5.0, 5.0, 5.0]
    summary = rtf_summary(synth, audio)
    assert summary["median"] == pytest.approx(0.04)
    assert summary["mean"] > 2.0
