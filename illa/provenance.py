"""Provenance tags carried by every record the pipelines produce.

Every judgment, statute section or benchmark item keeps where it came from and
under which licence, so a dataset can be audited, attributed, or rebuilt
without one source.
"""
from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field

# Sources the pipelines are allowed to pull from. Anything else is rejected,
# so a scraped source cannot slip back in unnoticed.
KNOWN_SOURCES: dict[str, dict[str, str]] = {
    "aws_sc_judgments": {
        "license": "CC-BY-4.0",
        "attribution": "Indian Supreme Court Judgments, AWS Open Data Registry "
        "(https://registry.opendata.aws/indian-supreme-court-judgments/), sourced from eCourts",
    },
    "aws_hc_judgments": {
        "license": "CC-BY-4.0",
        "attribution": "Indian High Court Judgments, AWS Open Data Registry "
        "(https://registry.opendata.aws/indian-high-court-judgments/), sourced from eCourts",
    },
    "india_code": {
        "license": "Government of India statute text (not copyrightable)",
        "attribution": "India Code, Legislative Department, Government of India (https://www.indiacode.nic.in/)",
    },
    "egazette": {
        "license": "Government of India gazette notification",
        "attribution": "The Gazette of India (https://egazette.gov.in/)",
    },
    "manual": {
        "license": "Project-authored",
        "attribution": "Written or reviewed by the ILLA team",
    },
}


class Provenance(BaseModel):
    source: str
    license: str
    attribution: str
    url: str | None = None
    retrieved_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    @classmethod
    def for_source(cls, source: str, url: str | None = None) -> "Provenance":
        if source not in KNOWN_SOURCES:
            raise ValueError(
                f"Unknown source {source!r}. Allowed sources: {sorted(KNOWN_SOURCES)}"
            )
        meta = KNOWN_SOURCES[source]
        return cls(source=source, license=meta["license"], attribution=meta["attribution"], url=url)
