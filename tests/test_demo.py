from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest  # demo group only

APP = Path(__file__).parents[1] / "demo" / "app.py"


def test_demo_diagnoses_an_example_with_the_heuristic() -> None:
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    app.sidebar.selectbox[0].set_value("heuristic")
    app.selectbox[0].set_value("python-missing-dependency")
    app.run()
    app.button[0].click()
    app.run()
    assert not app.exception
    assert app.metric[0].value == "dependency"
    assert any("No matching distribution" in code.value for code in app.code)
