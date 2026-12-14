"""Which code applies to a matter, given its dates.

Rules encoded here (all subject to review by an advocate before release):

* Substantive criminal law follows the date of the offence. Article 20(1) of the
  Constitution bars convicting under a law not in force when the act was done,
  or imposing a greater penalty than the law then in force. Offences on or after
  1 July 2024 fall under the BNS; earlier offences under the IPC.
* Procedure follows BNSS s.531(2): an appeal, application, trial, inquiry or
  investigation pending immediately before 1 July 2024 continues under the CrPC.
  Proceedings started on or after that date go under the BNSS, even for an
  offence committed earlier. Mixed cases are flagged for review.
* Evidence: the BSA has no savings clause like BNSS s.531. Which Act governs a
  trial that straddles the date is unsettled, so it is always flagged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

NEW_CODES_COMMENCED = date(2024, 7, 1)


@dataclass
class CodeChoice:
    substantive: str            # "IPC" | "BNS"
    procedure: str              # "CrPC" | "BNSS"
    evidence: str               # "IEA" | "BSA"
    reasons: list[str] = field(default_factory=list)
    needs_review: list[str] = field(default_factory=list)


def choose_codes(
    offence_date: date,
    proceeding_started: date | None = None,
    trial_started: date | None = None,
) -> CodeChoice:
    """Pick IPC/BNS, CrPC/BNSS and IEA/BSA for a criminal matter.

    ``proceeding_started`` is when the investigation (FIR) or complaint began.
    ``trial_started`` is when evidence began to be recorded, if known.
    """
    c = NEW_CODES_COMMENCED
    reasons: list[str] = []
    review: list[str] = []

    if offence_date < c:
        substantive = "IPC"
        reasons.append(
            f"Offence on {offence_date.isoformat()} is before {c.isoformat()}: IPC applies (Art. 20(1))."
        )
    else:
        substantive = "BNS"
        reasons.append(f"Offence on {offence_date.isoformat()} is on or after {c.isoformat()}: BNS applies.")

    started = proceeding_started or offence_date
    if proceeding_started is None:
        review.append("Proceeding start date unknown; assumed to be the offence date.")
    if started < c:
        procedure = "CrPC"
        reasons.append("Investigation or proceeding pending before 1 July 2024: CrPC continues (BNSS s.531(2)).")
    else:
        procedure = "BNSS"
        reasons.append("Proceeding started on or after 1 July 2024: BNSS applies.")
        if substantive == "IPC":
            review.append("Old offence with a new proceeding: IPC with BNSS procedure. Check current case law.")

    trial = trial_started or started
    evidence = "IEA" if trial < c else "BSA"
    reasons.append(f"Evidence: {evidence} assumed from the trial start date.")
    if (trial < c) != (started < c) or (offence_date < c) != (trial < c):
        review.append("Evidence law for a matter straddling 1 July 2024 is unsettled (no BSA savings clause).")

    return CodeChoice(substantive, procedure, evidence, reasons, review)


def statute_date_for(act: str, offence_date: date, proceeding_started: date | None = None) -> date:
    """The date whose version of ``act`` should be quoted.

    Substantive provisions are quoted as on the offence date; procedural ones as
    on the date the proceeding started.
    """
    if act.upper() in {"CRPC", "BNSS"}:
        return proceeding_started or offence_date
    return offence_date
