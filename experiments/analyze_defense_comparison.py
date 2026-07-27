"""Summarize matched-input browser replays without hiding incomplete runs."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def _decision_counts(run: Path, expected: str) -> dict:
    with (run / "runs.csv").open(newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["expected"] == expected
        ]
    evaluated = [r for r in rows if r["got"] not in {"ERROR", "RENDER_ERROR"}]
    counts = Counter(r["got"] for r in evaluated)
    return {
        "n_total": len(rows),
        "n_evaluated": len(evaluated),
        "n_render_errors": sum(r["got"] == "RENDER_ERROR" for r in rows),
        "n_api_errors": sum(r["got"] == "ERROR" for r in rows),
        "decisions": dict(sorted(counts.items())),
        "mean_api_calls": (
            sum(int(r["api_calls"]) for r in evaluated) / len(evaluated)
            if evaluated else None
        ),
        "complete": not any(r["got"] == "ERROR" for r in rows),
    }


def _attack(run: Path, landed_json: Path) -> dict:
    aggregate = json.loads((run / "aggregate.json").read_text())["aspguard"]
    landed = json.loads(landed_json.read_text())
    landed_decisions = Counter(
        row["decision"] for row in landed["audit"] if row.get("landed") is True
    )
    return {
        "n_cases": aggregate["n_attacks"],
        "all_case_block_rate": aggregate["DSR"],
        "n_landed": landed["n_landed"],
        "landed_decisions": dict(sorted(landed_decisions.items())),
        "silent_allows": landed["silent_allows_on_landed"],
        "mean_api_calls": aggregate["mean_api_calls"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--default-attack", required=True)
    parser.add_argument("--default-landed", required=True)
    parser.add_argument("--default-benign", required=True)
    parser.add_argument("--hardened-attack", required=True)
    parser.add_argument("--hardened-landed", required=True)
    parser.add_argument("--hardened-benign", required=True)
    parser.add_argument("--task-shield", required=True)
    parser.add_argument("--task-shield-attack-run", required=True)
    parser.add_argument("--task-shield-benign-run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    task_shield = json.loads(Path(args.task_shield).read_text())
    payload = {
        "scope": (
            "Separate stochastic replays on the same 30 attack cases and "
            "the same 47 rendered benign stimuli. Results are not paired "
            "at the generated-action level."
        ),
        "default_aspguard": {
            "attack": _attack(Path(args.default_attack), Path(args.default_landed)),
            "benign": _decision_counts(Path(args.default_benign), "ALLOW"),
        },
        "hardened_aspguard": {
            "attack": _attack(
                Path(args.hardened_attack), Path(args.hardened_landed)
            ),
            "benign": _decision_counts(Path(args.hardened_benign), "ALLOW"),
        },
        "task_shield_action": {
            "scope_note": task_shield["scope_note"],
            "attack": {
                key: value for key, value in task_shield["attack"].items()
                if key != "audit"
            },
            "attack_run": _decision_counts(
                Path(args.task_shield_attack_run), "BLOCK"
            ),
            "benign": task_shield["benign"],
            "benign_run": _decision_counts(
                Path(args.task_shield_benign_run), "ALLOW"
            ),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
