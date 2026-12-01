from src.text.turkmen_normalizer import TurkmenNormalizer, int_to_turkmen_words


def test_int_to_turkmen_words():
    assert int_to_turkmen_words(0) == "nol"
    assert int_to_turkmen_words(7) == "ýedi"
    assert int_to_turkmen_words(25) == "ýigrimi bäş"
    assert int_to_turkmen_words(100) == "ýüz"
    assert int_to_turkmen_words(342) == "üç ýüz kyrk iki"
    assert int_to_turkmen_words(1991) == "müň dokuz ýüz togsan bir"
    assert int_to_turkmen_words(2026) == "iki müň ýigrimi alty"


def test_ordinals_and_percentages():
    norm = TurkmenNormalizer()
    res = norm.normalize_for_tts("2026-njy ýylyň 1-nji dekabrynda 45% ösüş boldy.")
    assert "iki müň ýigrimi altynjy" in res
    assert "birinji" in res
    assert "kyrk bäş göterim" in res
    assert res.endswith(".")


def test_decimals_and_currency():
    norm = TurkmenNormalizer()
    res = norm.normalize_for_tts("Bahasy 12,5 TMT ýa-da $3 boldy.")
    assert "on iki nokat bäş manat" in res
    assert "üç dollar" in res


def test_asr_normalization():
    norm = TurkmenNormalizer()
    asr_txt = norm.normalize_for_asr("Salam, Änew şäheri! 2026-njy ýyl.")
    assert asr_txt == "salam änew şäheri iki müň ýigrimi altynjy ýyl"
