"""Streamlit AppTest smoke tests: the app loads a pre-trained artefact and never trains."""

import os
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
SPAM = "WINNER!! You have won a 1000 pound prize. Call 09061701461 now to claim your reward"


@pytest.fixture(scope="module", autouse=True)
def app_env(trained, tmp_path_factory):
    old = {k: os.environ.get(k) for k in ("SPAMSHIELD_MODELS_DIR", "SPAMSHIELD_LOG_PATH")}
    os.environ["SPAMSHIELD_MODELS_DIR"] = str(trained["models_dir"])
    os.environ["SPAMSHIELD_LOG_PATH"] = str(tmp_path_factory.mktemp("logs") / "predictions.jsonl")
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _run():
    return AppTest.from_file(str(APP), default_timeout=90).run()


def test_app_starts_with_three_sections():
    at = _run()
    assert not at.exception
    assert len(at.tabs) == 3


def test_spam_message_is_classified_and_explained():
    at = _run()
    at.text_area(key="msg").set_value(SPAM).run()
    at.button(key="analyse").click().run()
    assert not at.exception
    assert at.session_state["result"]["is_spam"] is True
    assert at.session_state["result"]["explanation"]["word"]


def test_empty_input_is_rejected_with_message():
    at = _run()
    at.button(key="analyse").click().run()
    assert not at.exception
    assert any("at least" in e.value for e in at.error)


def test_robustness_probe_and_drift_demo_run_without_errors():
    at = _run()
    at.text_area(key="msg").set_value(SPAM).run()
    at.button(key="analyse").click().run()
    at.button(key="perturb").click().run()
    assert not at.exception
    at.button(key="simulate").click().run()
    assert not at.exception
    assert any("DRIFT ALERT" in e.value for e in at.error)
