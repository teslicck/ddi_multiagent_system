import json

import pytest

from reference_chat import harness
from reference_chat.harness import EXAMPLES, Harness, REGISTRY, check_citations
from reference_chat.index import build_index
from reference_chat.index import after_read
from reference_chat.skills import run_script


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "CACHE", tmp_path)
    return build_index(tmp_path / "vectors.sqlite")


@pytest.mark.parametrize("index,expected", list(enumerate(
    ["GUIDE-PAIR", "GUIDE-ABSENCE", "GUIDE-VERSION", "CAT-PUB", "75 %", "нет в базе", "тревожный признак"])))
def test_demo(index, expected, db):
    turn = Harness(EXAMPLES[index], db)
    turn.advance()
    if index == 4:
        assert turn.pending and not turn.answer
        turn.advance(True)
    if index in (5, 6):
        assert turn.reason == expected and not turn.answer
    else:
        assert expected in turn.answer and turn.reason == "готово"
    if index == 2:
        assert any(r["id"] == "OLD-VERSION" for r in turn.found)
        assert not check_citations("словарь [OLD-VERSION]", turn.found)
    if index == 3:
        assert "LIT" in turn.answer
    assert [json.loads(s) for s in turn.file.read_text(encoding="utf-8").splitlines()] == turn.trace


def test_rejections(db):
    for name,args,reason in [("other", {}, "неизвестный инструмент"), ("export", {}, "вызов запрещён"),
                             ("guard", {"x":"user@example.com"}, "аргументы отклонены")]:
        turn = Harness("user@example.com", db)
        turn.queue = [(name, args)]
        turn.advance()
        assert turn.reason == reason and not turn.answer
        assert "user@example.com" not in turn.file.read_text(encoding="utf-8")
    assert all(v["additionalProperties"] is False for v in REGISTRY.values())
    with pytest.raises(ValueError):
        run_script("source-card", "../other.py", "test")


def test_decline_and_limit(db):
    turn = Harness(EXAMPLES[4], db)
    turn.advance()
    turn.advance(False)
    assert turn.reason == "вызов запрещён" and not turn.answer
    turn = Harness(EXAMPLES[0], db, budget=2)
    turn.advance()
    assert turn.reason == "лимит шагов" and len(turn.trace) == 2


def test_model_cannot_invent_answer(db, monkeypatch):
    monkeypatch.setattr(harness, "complete", lambda *args: "лечение [FAKE]")
    turn = Harness(EXAMPLES[0], db, model=True)
    turn.advance()
    assert not turn.answer and turn.reason == "ответ модели не подтверждён"


def test_read_hook():
    with pytest.raises(ValueError):
        after_read("Контакт: student@example.org")


def test_ui_approval(db):
    from streamlit.testing.v1 import AppTest
    page = next((harness.ROOT.parent / "pages").glob("2_*.py"))
    ui = AppTest.from_file(str(page), default_timeout=45).run()
    ui.chat_input[0].set_value(EXAMPLES[4]).run()
    assert ui.session_state["reference_dialog"][-1].pending
    next(b for b in ui.button if b.label == "Разрешить один вызов").click().run()
    assert not ui.exception
    assert ui.session_state["reference_dialog"][-1].answer == "75 % [GUIDE-COVER]"
