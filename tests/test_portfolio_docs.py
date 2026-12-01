from pathlib import Path

def test_portfolio_documents_exist():
    root = Path(__file__).parents[1]
    assert (root / "README.md").exists()
    assert (root / "docs" / "architecture.md").exists()
    assert (root / "reports" / "evaluation_report.md").exists()

