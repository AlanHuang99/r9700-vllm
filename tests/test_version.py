"""The package version is kept in two places (pyproject.toml and the package's __init__.py); they must match."""
import tomllib
from pathlib import Path

import r9700_vllm


def test_version_matches_pyproject():
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    assert r9700_vllm.__version__ == project["version"]
