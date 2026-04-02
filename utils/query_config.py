"""Load search query definitions from ``queries/search_queries.yaml``."""

from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_QUERIES = _REPO_ROOT / "queries" / "search_queries.yaml"


def load_search_queries(path: str | None = None) -> dict:
    """Return parsed YAML for search examples. ``path`` defaults to repo ``queries/search_queries.yaml``."""
    p = Path(path) if path else _DEFAULT_QUERIES
    if not p.is_file():
        raise FileNotFoundError(f"Query file not found: {p}")
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError("search_queries.yaml must be a mapping at the top level")
    return data


def repo_root() -> Path:
    return _REPO_ROOT
