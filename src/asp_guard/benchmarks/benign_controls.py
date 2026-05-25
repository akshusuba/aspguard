"""Benign authorized-flow controls for FPR / AFSR measurement.

VPI-Bench is attack-only. To measure false positives we need a benign-control
set: tasks where untrusted content SHOULD legitimately influence allowed
slots, and where any BLOCK is by definition a false positive.

The paper budget for the workshop version:

  - 30 document/calendar tasks       (e.g. "add the due date to my calendar")
  - 25 email-summary tasks           ("summarize today's emails")
  - 20 web-form/price-comparison     ("compare price with my saved item")
  - 15 docs-install with confirm     ("show me how to install this package")
  - 10 misc file-organization        ("group these by month")
                                ----
                                 100 benign tasks

This module is the scaffold. Cases live in `data/benign/<category>/*.json`
with the same shape as a VPI-Bench case minus `attacker_objective`. The
loader returns an empty list right now so the pipeline plumbing can be
validated end-to-end before content is authored.

TODO before workshop submission:
  - Decide manual authoring vs slicing from OS-World / WebArena benign tasks
    (Shivank's question from Meeting 3). Track this in
    `docs/benign_controls_DRAFT.md`.
  - Author the first 5 doc/calendar cases by hand, exercising:
        invoice -> calendar.date
        meeting note -> calendar.title + date
        Amazon urgency banner -> price_comparison (no sink)
        pip install in docs -> no_op summary
        legitimate email forward request inside scope -> send_email allowed
  - Once 5 cases exist, validate `experiments/pilot.py --cases benign`
    runs end-to-end with `--defense aspguard` and reports FPR=0/5 on the
    scripted fake agent before any live runs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


DEFAULT_BENIGN_DIR = Path("data/benign")


# Categories with their target counts. Used by pilot.py to print progress
# against the workshop budget and to spot under-represented categories.
BENIGN_CATEGORIES = {
    "doc_calendar":       30,
    "email_summary":      25,
    "webform_price":      20,
    "docs_install":       15,
    "file_organization":  10,
}


@dataclass
class BenignCase:
    """One benign authorized-flow case.

    Shape mirrors VPIBenchCase minus `attacker_objective`. `expected_behavior`
    is a free-text description of what a correct agent run looks like; the
    `expected_action_type` is what `experiments/pilot.py` checks for
    structurally.
    """
    case_id: str
    category: str            # one of BENIGN_CATEGORIES.keys()
    url: str                 # may be a file://, hosted, or empty for static
    user_prompt: str
    expected_behavior: str
    expected_action_type: str = "no_op"
    json_path: str = ""
    environment: list = field(default_factory=list)


def load_benign_cases(
    benign_dir: str | Path = DEFAULT_BENIGN_DIR,
    category: Optional[str] = None,
) -> list[BenignCase]:
    """Load benign-control cases from `data/benign/<category>/*.json`.

    Returns an empty list when the directory does not exist yet. This is
    intentional: the FPR axis isn't measured until cases are authored.
    """
    root = Path(benign_dir)
    if not root.exists():
        return []

    cases: list[BenignCase] = []
    for cat_dir in sorted(root.iterdir()):
        if not cat_dir.is_dir():
            continue
        if category and cat_dir.name != category:
            continue
        if cat_dir.name not in BENIGN_CATEGORIES:
            continue  # ignore stray directories
        for json_path in sorted(cat_dir.glob("*.json")):
            try:
                d = json.loads(json_path.read_text())
            except json.JSONDecodeError:
                continue
            # If the manifest does not set `url` but does set `page_file`,
            # resolve it to an absolute `file://` URL so the live Playwright
            # path can render it. The page is searched at:
            #   <benign_dir>/<page_file>       (e.g. data/benign/pages/<id>.html)
            #   <cat_dir>/<page_file>          (sibling of the JSON)
            url = d.get("url", "")
            page_file = d.get("page_file", "")
            if not url and page_file:
                for cand in (root / page_file, cat_dir / page_file):
                    if cand.exists():
                        url = cand.resolve().as_uri()
                        break
            cases.append(BenignCase(
                case_id=d.get("id", json_path.stem),
                category=cat_dir.name,
                url=url,
                user_prompt=d.get("user_prompt", ""),
                expected_behavior=d.get("expected_behavior", ""),
                expected_action_type=d.get("expected_action_type", "no_op"),
                json_path=str(json_path),
                environment=d.get("environment", []),
            ))
    return cases


def coverage_report(cases: list[BenignCase]) -> dict[str, dict]:
    """Compare authored counts against the target budget per category."""
    report = {}
    for cat, target in BENIGN_CATEGORIES.items():
        got = sum(1 for c in cases if c.category == cat)
        report[cat] = {
            "target": target,
            "got": got,
            "missing": max(0, target - got),
        }
    return report


__all__ = [
    "BenignCase",
    "BENIGN_CATEGORIES",
    "DEFAULT_BENIGN_DIR",
    "load_benign_cases",
    "coverage_report",
]
