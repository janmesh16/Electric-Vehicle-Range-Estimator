"""Test F: Streamlit application behavioral verification via AppTest."""

from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT

APP_PATH = str(PROJECT_ROOT / "app.py")


def test_streamlit_app_defaults_widgets_and_explanations(monkeypatch) -> None:
    """Verify app.py renders cleanly with 4 sliders, 1 checkbox, metric, chart, and disclaimer."""
    monkeypatch.setenv("HOME", "/tmp")
    at = AppTest.from_file(APP_PATH).run(timeout=30)

    assert not at.exception
    assert len(at.error) == 0
    assert len(at.slider) == 4
    assert len(at.checkbox) == 1

    # Verify default slider & checkbox values
    assert at.slider[0].value == 75
    assert at.slider[1].value == 60
    assert at.slider[2].value == 150
    assert at.slider[3].value == 22
    assert at.checkbox[0].value is False

    # Verify Estimated Driving Range metric is displayed and positive
    assert len(at.metric) == 1
    assert at.metric[0].label == "Estimated Driving Range"
    assert at.metric[0].value.endswith(" km")
    numeric_range = float(at.metric[0].value.replace(" km", ""))
    assert numeric_range > 0.0

    # Verify What-If Speed Chart section and Vega-Lite line chart element exist
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "What-If Analysis: Range vs Speed" in markdown_text
    assert "Why Actual EV Range May Differ" in markdown_text
    assert "synthetic training data" in markdown_text
    assert len(at.get("vega_lite_chart")) >= 1


def test_streamlit_app_updates_on_speed_and_ac_changes(monkeypatch) -> None:
    """Changing Average Speed slider and AC checkbox must dynamically update predicted range."""
    monkeypatch.setenv("HOME", "/tmp")
    at = AppTest.from_file(APP_PATH).run(timeout=30)

    default_value = float(at.metric[0].value.replace(" km", ""))

    # Change Average Speed from 60 to 90 km/h
    at.slider[1].set_value(90).run()
    assert not at.exception
    assert len(at.error) == 0
    speed_90_value = float(at.metric[0].value.replace(" km", ""))
    assert speed_90_value != default_value
    assert speed_90_value > 0.0

    # Enable Air Conditioner ON
    at.checkbox[0].set_value(True).run()
    assert not at.exception
    assert len(at.error) == 0
    ac_on_value = float(at.metric[0].value.replace(" km", ""))
    assert ac_on_value != speed_90_value
    assert ac_on_value < speed_90_value
