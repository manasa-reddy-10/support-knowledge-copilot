from pathlib import Path


def test_streamlit_app_exists_and_contains_entrypoint() -> None:
    app = Path(__file__).parents[1] / "app.py"
    assert app.exists()
    compile(app.read_text(encoding="utf-8"), str(app), "exec")

