from pathlib import Path


def test_readme_tables_match_the_saved_results() -> None:
    readme = Path("README.md").read_text()
    tables = Path("results/test/readme_tables.md").read_text().strip().split("\n\n")
    assert len(tables) >= 7
    for table in tables:
        assert table in readme, "run scripts/readme_results.py and paste its tables"


def test_real_traffic_tables_match_the_saved_results() -> None:
    readme = Path("README.md").read_text()
    tables = Path("results/real_traffic/readme_tables.md").read_text().strip().split("\n\n")
    assert len(tables) == 3
    for table in tables:
        assert table in readme, "run scripts/real_traffic_report.py and paste its tables"
