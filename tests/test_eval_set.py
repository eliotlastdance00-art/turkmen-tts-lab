from src.eval.build_eval_set import select_cv_items, tier_a_val_items
from src.eval.eval_set import GOLDEN_CATEGORY_ITEMS, EvalItem, load_eval_set, write_eval_set


def _cv_row(client_id, sentence, path="clip.mp3"):
    return {"client_id": client_id, "path": path, "sentence": sentence}


def test_golden_category_items_keep_the_original_ten_sentences():
    assert len(GOLDEN_CATEGORY_ITEMS) == 10
    assert GOLDEN_CATEGORY_ITEMS[0].id == "tk_01"
    assert all(item.ref_audio is None for item in GOLDEN_CATEGORY_ITEMS)


def test_eval_set_round_trips_through_csv(tmp_path):
    items = [
        EvalItem(id="cv_0001", category="cv_read", text="Salam, dünýä!", ref_audio="clips/a.mp3", speaker="abc", source="cv"),
        EvalItem(id="tk_01", category="diacritics", text="Änew şäheri."),
    ]
    csv_path = tmp_path / "eval.csv"
    write_eval_set(items, csv_path)
    assert load_eval_set(csv_path) == items


def test_select_cv_items_drops_training_sentences_and_training_speakers():
    rows = [
        _cv_row("229bf5ea" + "x" * 20, "Bu gürleýji okuwda bar we aýrylmaly."),
        _cv_row("11111111" + "y" * 20, "Bu sözlem okuw toplumynda eýýäm bar."),
        _cv_row("22222222" + "z" * 20, "Täze gürleýjiniň täze sözlemi gaty gowy."),
    ]
    items = select_cv_items(
        rows,
        exclude_texts={"bu sözlem okuw toplumynda eýýäm bar"},
        exclude_speaker_prefixes={"229bf5ea"},
        n=10,
    )
    assert [i.text for i in items] == ["Täze gürleýjiniň täze sözlemi gaty gowy."]
    assert items[0].source == "cv"
    assert items[0].ref_audio == "clips/clip.mp3"


def test_select_cv_items_caps_per_speaker_dedupes_and_filters_length():
    rows = [_cv_row("33333333abc", f"Bu ýeterlik uzyn synag sözlemi {w}.") for w in ["bir", "iki", "üç", "dört"]]
    rows.append(_cv_row("44444444abc", "Bu ýeterlik uzyn synag sözlemi bir."))  # duplicate text
    rows.append(_cv_row("55555555abc", "Gysga."))  # too short
    items = select_cv_items(rows, exclude_texts=set(), exclude_speaker_prefixes=set(), n=10, max_per_speaker=2)
    assert len(items) == 2
    assert {i.speaker for i in items} == {"33333333"}


def test_select_cv_items_is_deterministic_and_respects_n():
    rows = [_cv_row(f"{k:08d}abc", f"Synag üçin ýeterlik uzyn sözlem belgisi {k}.") for k in range(50)]
    a = select_cv_items(rows, exclude_texts=set(), exclude_speaker_prefixes=set(), n=7, seed=3)
    b = select_cv_items(rows, exclude_texts=set(), exclude_speaker_prefixes=set(), n=7, seed=3)
    assert len(a) == 7
    assert a == b


def test_tier_a_val_items_keep_only_tier_a_rows():
    rows = [
        {"clip_id": "tierA_cv_1", "audio_path": "wavs/a.wav", "speaker_id": "cv_1", "tier": "tierA_studio_32k", "text": "Töwerek asuda."},
        {"clip_id": "tierB_9", "audio_path": "wavs/b.wav", "speaker_id": "yt_x", "tier": "tierB_read_16k", "text": "asr tekst"},
    ]
    items = tier_a_val_items(rows)
    assert items == [
        EvalItem(id="tierA_cv_1", category="tierA_val", text="Töwerek asuda.", ref_audio="wavs/a.wav", speaker="cv_1", source="tierA_val")
    ]


def test_bundle_for_kaggle_copies_only_cv_clips_and_writes_metadata(tmp_path):
    import json

    from src.eval.build_eval_set import bundle_for_kaggle

    cv_root = tmp_path / "cv"
    (cv_root / "clips").mkdir(parents=True)
    (cv_root / "clips" / "a.mp3").write_bytes(b"fake")
    items = [
        EvalItem("cv_0001", "cv_read", "Salam dost.", ref_audio="clips/a.mp3", speaker="s", source="cv"),
        EvalItem("tierA_1", "tierA_val", "Töwerek.", ref_audio="wavs/x.wav", speaker="cv_1", source="tierA_val"),
    ]
    bundle = tmp_path / "bundle"
    copied = bundle_for_kaggle(items, cv_root, bundle, "owner/tk-tts-golden-eval-v2")
    assert copied == 1
    assert (bundle / "clips" / "a.mp3").read_bytes() == b"fake"
    assert load_eval_set(bundle / "golden_eval_v2.csv") == items
    assert json.loads((bundle / "dataset-metadata.json").read_text())["id"] == "owner/tk-tts-golden-eval-v2"


def test_select_cv_items_drops_sentences_with_non_turkmen_letters():
    rows = [
        _cv_row("66666666abc", "Köpеk nämе jоgap bеrеndir öýdýäňiz?"),  # Cyrillic е / о look-alikes
        _cv_row("77777777abc", "Edil şu ýerde sahnamyza James Cook gelýär."),  # C is not a Turkmen letter
        _cv_row("88888888abc", "Oglanlaryñ biri türkmençilige bolan ýigrenjini beýan etdi."),  # ñ instead of ň
        _cv_row("99999999abc", "Oglanlaryň biri gowy kitap okady, sebäbi wagty bardy."),
    ]
    items = select_cv_items(rows, exclude_texts=set(), exclude_speaker_prefixes=set(), n=10)
    assert [i.speaker for i in items] == ["99999999"]


def test_has_only_turkmen_letters_ignores_punctuation_digits_and_case():
    from src.eval.build_eval_set import has_only_turkmen_letters

    assert has_only_turkmen_letters("Salam! 2026-njy ýyl, ŽURNAL «täze».")
    assert not has_only_turkmen_letters("Köpеk")
    assert not has_only_turkmen_letters("Quiz")
