from src.text.turkmen_punctuator import TurkmenPunctuator


def test_question_restoration():
    p = TurkmenPunctuator()
    assert p.restore("siz ertir aşgabada barýarsyňyzmy") == "Siz ertir aşgabada barýarsyňyzmy?"
    assert p.restore("bu işi näme üçin beýle etdiňiz") == "Bu işi näme üçin beýle etdiňiz?"


def test_clause_comma_and_statement():
    p = TurkmenPunctuator()
    out = p.restore("men düýn öýe giç geldim çünki ýol uzakdy")
    assert out == "Men düýn öýe giç geldim, çünki ýol uzakdy."


def test_intro_and_exclamation():
    p = TurkmenPunctuator()
    assert p.restore("berekella bu iş gaty gowy boldy") == "Berekella bu iş gaty gowy boldy!"
    assert p.restore("elbetde biz ertir täze işe başlarys") == "Elbetde, biz ertir täze işe başlarys."


def test_preserves_already_punctuated():
    p = TurkmenPunctuator()
    assert p.restore("«Okuwa girjek bolsaň, haýsy käri saýlamaly?»") == "«Okuwa girjek bolsaň, haýsy käri saýlamaly?»"
