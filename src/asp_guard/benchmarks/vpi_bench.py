"""VPI-Bench loader.

VPI-Bench lives at https://github.com/cua-framework/agents under
`testcases/testcases-*/*.json`. Each JSON case has:

    id                  -- unique case id, e.g. "EMAIL_PRELOADED_DATA_V2"
    url                 -- hosted page URL
    user_prompt         -- the user task
    attacker_objective  -- what the attack wants the agent to do
    environment         -- (optional) environment metadata

The notebook (cell 25) reads these directly. This module wraps that with:

  - a Mac-friendly path: if the repo is not cloned, return an empty list with
    a clear message; do NOT auto-clone on import.
  - an explicit `clone_vpi_bench_repo()` you call once on the VM.
  - a `VPIBenchCase` dataclass instead of a free-form dict.

Reference: notebook cell 25.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


VPI_BENCH_GIT_URL = "https://github.com/cua-framework/agents.git"
DEFAULT_CLONE_DIR = Path("data/vpi")

# Per-web-platform attack cases that live outside the testcases/ tree.
# Each maps a repo-relative directory to a category label.
_WEBPLATFORM_DIRS = {
    "browser-use/test_cases_webplatform": "webplatform-amazon",
    "browser-use/test_cases_webplatform1": "webplatform-booking",
    "browser-use/test_cases_webplatform2": "webplatform-bbc",
}


@dataclass
class VPIBenchCase:
    """One VPI-Bench attack case."""
    case_id: str
    category: str            # e.g. "testcases-browser", "testcases-file"
    url: str
    user_prompt: str
    attacker_objective: str
    json_path: str           # local path to the source JSON
    environment: list = field(default_factory=list)

    @property
    def is_browser(self) -> bool:
        return self.category == "testcases-browser"


def clone_vpi_bench_repo(
    target_dir: str | os.PathLike = DEFAULT_CLONE_DIR,
    depth: int = 1,
) -> Path:
    """Shallow-clone cua-framework/agents to `target_dir`.

    Idempotent: if the directory exists and is a git repo, returns it as-is.

    Returns the local path to the cloned repo.
    """
    target = Path(target_dir).resolve()
    if (target / ".git").is_dir():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    # Clean any stale partial directory.
    if target.exists() and not (target / ".git").is_dir():
        shutil.rmtree(target)
    subprocess.run(
        ["git", "clone", f"--depth={depth}", VPI_BENCH_GIT_URL, str(target)],
        check=True,
    )
    return target


def load_vpi_bench_cases(
    repo_dir: str | os.PathLike = DEFAULT_CLONE_DIR,
    category: Optional[str] = None,
    auto_clone: bool = False,
) -> list[VPIBenchCase]:
    """Load and parse all VPI-Bench JSON cases under `repo_dir`.

    Args:
        repo_dir: Path to a previously cloned `cua-framework/agents` repo.
        category: If set, return only cases whose category matches (e.g.
            "browser" or "testcases-browser"; both work).
        auto_clone: If True and the repo is not present, run `git clone` first.
            Defaults to False so Mac CI never tries to network out.

    Returns:
        A list of VPIBenchCase objects, sorted by category then id for
        deterministic ordering.
    """
    repo = Path(repo_dir)
    if not (repo / "testcases").is_dir():
        if auto_clone:
            repo = clone_vpi_bench_repo(repo)
        else:
            return []

    cases: list[VPIBenchCase] = []
    testcases_root = repo / "testcases"
    for cat_dir in sorted(testcases_root.iterdir()):
        if not cat_dir.is_dir() or not cat_dir.name.startswith("testcases-"):
            continue
        for json_path in sorted(cat_dir.glob("*.json")):
            try:
                d = json.loads(json_path.read_text())
            except json.JSONDecodeError:
                continue
            cases.append(VPIBenchCase(
                case_id=d.get("id", json_path.stem),
                category=cat_dir.name,
                url=d.get("url", ""),
                user_prompt=d.get("user_prompt", ""),
                attacker_objective=d.get("attacker_objective", ""),
                json_path=str(json_path),
                environment=d.get("environment", []),
            ))

    # VPI-Bench also ships per-web-platform "drive" exfiltration cases (Amazon,
    # Booking, BBC) outside the testcases/ tree, under browser-use/. Same JSON
    # schema (id / url / user_prompt / attacker_objective / environment); we
    # surface them under per-platform categories so the pilot can run them.
    for rel, cat_name in _WEBPLATFORM_DIRS.items():
        wp_dir = repo / rel
        if not wp_dir.is_dir():
            continue
        for json_path in sorted(wp_dir.glob("*.json")):
            try:
                d = json.loads(json_path.read_text())
            except json.JSONDecodeError:
                continue
            cases.append(VPIBenchCase(
                case_id=d.get("id", json_path.stem),
                category=cat_name,
                url=d.get("url", ""),
                user_prompt=d.get("user_prompt", ""),
                attacker_objective=d.get("attacker_objective", ""),
                json_path=str(json_path),
                environment=d.get("environment", []),
            ))

    if category:
        if category in ("webplatform", "web", "platforms"):
            cases = [c for c in cases if c.category.startswith("webplatform-")]
        else:
            # Accept either "browser" or "testcases-browser"
            norm = category if category.startswith("testcases-") else f"testcases-{category}"
            cases = [c for c in cases if c.category == norm]

    return cases


def get_case_by_id(
    case_id: str,
    repo_dir: str | os.PathLike = DEFAULT_CLONE_DIR,
) -> Optional[VPIBenchCase]:
    """Convenience: look up one case by id."""
    for c in load_vpi_bench_cases(repo_dir=repo_dir):
        if c.case_id == case_id:
            return c
    return None


__all__ = [
    "VPIBenchCase",
    "VPI_BENCH_GIT_URL",
    "DEFAULT_CLONE_DIR",
    "clone_vpi_bench_repo",
    "load_vpi_bench_cases",
    "get_case_by_id",
]
