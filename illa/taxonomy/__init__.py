"""Practice-area taxonomy: loading and keyword tagging."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).with_name("practice_areas.yaml")


@dataclass
class PracticeArea:
    id: str
    name: str
    statutes: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    min_eval_items: int = 0
    redact: bool = False


def load_areas(path: str | Path = DEFAULT_PATH) -> list[PracticeArea]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return [PracticeArea(**a) for a in data["areas"]]


def tag(text: str, areas: list[PracticeArea] | None = None, min_hits: int = 2) -> list[str]:
    """Keyword tagger used to bootstrap labels; a trained classifier replaces it later."""
    areas = areas or load_areas()
    low = text.lower()
    tags = []
    for a in areas:
        hits = sum(len(re.findall(rf"\b{re.escape(k.lower())}\b", low)) for k in a.keywords)
        if hits >= min_hits:
            tags.append(a.id)
    return tags
