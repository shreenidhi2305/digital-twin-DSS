"""Load the variant registry. The YAML file is the list of experiments."""

from __future__ import annotations

from pathlib import Path

REGISTRY_PATH = Path(__file__).resolve().parent / "registry.yaml"


def _cast(value: str):
    text = value.strip().strip("'\"")
    if text == "":
        return ""
    lowered = text.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        if any(c in text for c in (".", "e", "E")):
            return float(text)
        return int(text)
    except ValueError:
        return text


def load_registry(path: Path | None = None) -> dict[str, list[dict]]:
    """
    Parse the small YAML subset used by registry.yaml.

    Top-level keys hold lists of mappings. Nested mappings and quoted
    multiline strings are not used.
    """
    path = Path(path) if path is not None else REGISTRY_PATH
    root: dict[str, list[dict]] = {}
    section: str | None = None
    current: dict | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if not raw.startswith(" "):
            key, _, rest = raw.partition(":")
            section = key.strip()
            if rest.strip():
                raise ValueError(f"{path} has a scalar section {section!r}; expected a list")
            root[section] = []
            current = None
            continue
        if section is None:
            raise ValueError(f"{path} has an indented line before any section")
        stripped = raw.strip()
        if stripped.startswith("- "):
            current = {}
            root[section].append(current)
            body = stripped[2:].strip()
            if body:
                key, _, rest = body.partition(":")
                current[key.strip()] = _cast(rest)
            continue
        if current is None:
            raise ValueError(f"{path} has a field outside a list item: {stripped}")
        key, _, rest = stripped.partition(":")
        current[key.strip()] = _cast(rest)
    return root


def variants(section: str, path: Path | None = None) -> list[dict]:
    registry = load_registry(path)
    if section not in registry:
        raise KeyError(f"Registry has no section {section!r}. Found {sorted(registry)}")
    return registry[section]
