from olmoearth_carbon import __version__


def test_project_starts_at_scaffold_version() -> None:
    assert __version__ == "0.1.0"
