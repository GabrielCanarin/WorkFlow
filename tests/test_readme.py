from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_english_readme_links_to_portuguese_translation():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "**English** | [Português](README.pt-BR.md)" in readme


def test_portuguese_readme_links_back_to_english():
    readme = (ROOT / "README.pt-BR.md").read_text(encoding="utf-8")

    assert "[English](README.md) | **Português**" in readme
