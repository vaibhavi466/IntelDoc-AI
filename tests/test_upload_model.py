import pytest

from src import upload_model


class FakeApi:
    calls = []

    def create_repo(self, repo_id, **kwargs):
        pass

    def upload_file(self, **kwargs):
        self.calls.append(kwargs)

    def upload_folder(self, **kwargs):
        self.calls.append(kwargs)


def test_only_model_files_are_uploaded(tmp_path, monkeypatch):
    for name in upload_model.MODEL_FILES + ["training_args.bin"]:
        (tmp_path / name).write_text("x")
    monkeypatch.setattr(upload_model, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(upload_model, "HfApi", FakeApi)
    monkeypatch.setattr(upload_model, "get_token", lambda: "token")
    upload_model.main("user/model")
    card, folder = FakeApi.calls
    assert b"Accuracy 0.907" in card["path_or_fileobj"]
    assert folder["folder_path"] == str(tmp_path)
    assert folder["allow_patterns"] == upload_model.MODEL_FILES


def test_stops_when_the_model_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(upload_model, "MODEL_DIR", tmp_path)
    with pytest.raises(SystemExit, match="Missing"):
        upload_model.main("user/model")
