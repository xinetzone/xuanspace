"""Tests for xs doctor version consistency checks (docs + mise.toml)."""

from pathlib import Path

from xs.commands.doctor_cmd import check_version_consistency


def _write_workspace(root: Path, requires_python: str, mise_python: str | None = None) -> None:
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "demo"\nrequires-python = "{requires_python}"\n',
        encoding="utf-8",
    )
    (root / "README.md").write_text("# demo\n\n需要 Python 3.14.6+。\n", encoding="utf-8")
    if mise_python is not None:
        (root / "mise.toml").write_text(
            f'[tools]\npython = "{mise_python}"\n',
            encoding="utf-8",
        )


def test_consistent_without_mise_toml(tmp_path: Path):
    _write_workspace(tmp_path, ">=3.14.6")

    result = check_version_consistency(tmp_path)

    assert result.status == "ok"
    assert result.version == ">=3.14.6"


def test_mise_python_matches_requires_python(tmp_path: Path):
    _write_workspace(tmp_path, ">=3.14.6", mise_python="3.14.6")

    result = check_version_consistency(tmp_path)

    assert result.status == "ok"


def test_mise_python_below_requires_python_is_error(tmp_path: Path):
    _write_workspace(tmp_path, ">=3.14.6", mise_python="3.14.5")

    result = check_version_consistency(tmp_path)

    assert result.status == "error"
    assert result.install_hint is not None
    assert "mise.toml:3.14.5" in result.install_hint


def test_mise_python_minor_only_resolves_latest_patch_and_is_ok(tmp_path: Path):
    # mise 将 "3.14" 解析为 3.14 系列的最新补丁版，可以满足 >=3.14.6
    _write_workspace(tmp_path, ">=3.14.6", mise_python="3.14")

    result = check_version_consistency(tmp_path)

    assert result.status == "ok"


def test_mise_python_lower_minor_is_error(tmp_path: Path):
    _write_workspace(tmp_path, ">=3.14.6", mise_python="3.13")

    result = check_version_consistency(tmp_path)

    assert result.status == "error"
    assert result.install_hint is not None
    assert "mise.toml:3.13" in result.install_hint


def test_malformed_mise_toml_is_warning(tmp_path: Path):
    _write_workspace(tmp_path, ">=3.14.6")
    (tmp_path / "mise.toml").write_text("[tools\npython = 3.14.6\n", encoding="utf-8")

    result = check_version_consistency(tmp_path)

    assert result.status == "warning"
    assert result.message is not None
    assert "mise.toml" in result.message


def test_doc_version_below_requires_python_is_error(tmp_path: Path):
    _write_workspace(tmp_path, ">=3.14.6")
    (tmp_path / "AGENTS.md").write_text("Python 3.13+\n", encoding="utf-8")

    result = check_version_consistency(tmp_path)

    assert result.status == "error"
    assert result.install_hint is not None
    assert "AGENTS.md:3.13+" in result.install_hint
