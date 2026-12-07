from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_assessment_updates_only_when_submitted(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    assert not app.exception
    assert any("255,347 historical applications" in str(item.value) for item in app.caption)

    app.form_submit_button[0].click().run()
    first_probability = app.session_state["probability"]

    app.slider[1].set_value(300)
    app.form_submit_button[0].click().run()

    assert not app.exception
    assert app.session_state["probability"] > first_probability
