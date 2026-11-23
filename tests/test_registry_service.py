import json

import pytest

from spamshield import registry, service
from spamshield.text import InputError


def test_artefact_round_trip_and_registry(trained):
    reg = registry.read_registry(trained["models_dir"])
    assert reg["latest"] == "v1"
    model, meta = registry.load_artefact(trained["models_dir"])
    assert meta["version"] == "v1" and len(meta["model_sha256"]) == 64
    assert registry.next_version(trained["models_dir"]) == "v2"
    assert model.predict(["Free entry! Text WIN to 80086 now"]).shape == (1,)


def test_tampered_artefact_is_rejected(trained, tmp_path):
    import shutil

    copy = tmp_path / "models"
    shutil.copytree(trained["models_dir"], copy)
    with open(copy / "v1" / "model.joblib", "ab") as fh:
        fh.write(b"tamper")
    with pytest.raises(registry.ArtefactError, match="Integrity"):
        registry.load_artefact(copy)


def test_missing_artefact_message(tmp_path):
    with pytest.raises(registry.ArtefactError, match="No model artefact"):
        registry.load_artefact(tmp_path)


def test_incomplete_artefact(trained, tmp_path):
    import shutil

    copy = tmp_path / "m"
    shutil.copytree(trained["models_dir"], copy)
    (copy / "v1" / "metadata.json").unlink()
    with pytest.raises(registry.ArtefactError, match="incomplete"):
        registry.load_artefact(copy)


def test_service_analyse_and_validation(artefact, tmp_path, monkeypatch):
    monkeypatch.setenv("SPAMSHIELD_LOG_PATH", str(tmp_path / "p.jsonl"))
    model, _ = artefact
    res = service.analyse(model, "WINNER!! claim your free prize now, call 09061701461")
    assert res["is_spam"] and res["label"] == "spam"
    assert res["confidence"] == res["p_spam"]
    assert res["explanation"]["word"]
    assert res["latency_ms"] > 0
    row = json.loads((tmp_path / "p.jsonl").read_text().splitlines()[0])
    assert "prize" not in json.dumps(row)
    ham = service.analyse(model, "ok see you at the cafe tonight", explain=False, log=False)
    assert not ham["is_spam"] and "explanation" not in ham
    with pytest.raises(InputError):
        service.analyse(model, "")
