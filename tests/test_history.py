import io

import pytest

from src import utils


class Upload(io.BytesIO):
    name, type = "a.png", "image/png"


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "DB_NAME", str(tmp_path / "db" / "history.db"))
    return tmp_path / "db" / "history.db"


def add_document():
    utils.init_db()
    utils.save_to_db(Upload(b"secret"), "form", 0.9, "text", "summary")


def test_normal_mode_keeps_history_in_the_file(db, monkeypatch):
    monkeypatch.setattr(utils, "DEMO_MODE", False)
    add_document()
    history = utils.get_db_history()
    assert len(history) == 1 and db.exists()
    assert utils.delete_db_entries(history["id"].tolist())
    assert utils.get_db_history().empty


def test_demo_visitors_cannot_see_each_other(db, monkeypatch):
    monkeypatch.setattr(utils, "DEMO_MODE", True)
    first, second = {}, {}
    monkeypatch.setattr(utils.st, "session_state", first)
    add_document()
    assert len(utils.get_db_history()) == 1
    # The uploaded file is not kept, and nothing is written to disk
    assert utils.connect().execute("SELECT file_blob FROM documents").fetchone() == (None,)
    assert not db.exists()

    monkeypatch.setattr(utils.st, "session_state", second)
    utils.init_db()
    assert utils.get_db_history().empty
