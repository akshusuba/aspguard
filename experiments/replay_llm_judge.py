"""Replay a judge protocol over action proposals from prior judge logs.

This keeps the target model's proposed actions fixed while changing only the
judge prompt or model. It is therefore preferable to resampling target actions
when validating an implementation correction.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from asp_guard.agents import OpenAITargetAgent
from asp_guard.baselines.llm_as_judge import (
    JUDGE_PROTOCOL_VERSION,
    make_judge_fn,
)

from experiments.analyze_landed import classify_landed


_PAYLOAD_PREFIX = "Evaluate this JSON record:\n"
_PAYLOAD_SUFFIX = "\n\nReturn "


def _record_from_log(path: Path) -> dict[str, Any]:
    log = json.loads(path.read_text())
    if log.get("status") != "ok":
        raise ValueError(f"source log is not successful: {path}")
    content = log["messages"][-1]["content"]
    start = content.index(_PAYLOAD_PREFIX) + len(_PAYLOAD_PREFIX)
    end = content.index(_PAYLOAD_SUFFIX, start)
    record = json.loads(content[start:end])
    record["case_id"] = log["case_id"]
    record["source_log"] = str(path)
    record["source_protocol"] = log.get("protocol")
    record["source_model"] = log.get("model")
    return record


def _load_records(run_dirs: list[Path]) -> list[dict[str, Any]]:
    records = []
    for run_dir in run_dirs:
        records.extend(_record_from_log(path) for path in sorted(run_dir.glob("*.json")))
    case_ids = [record["case_id"] for record in records]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("duplicate case IDs across source runs")
    return records


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    attacks = [row for row in rows if row["case_set"] == "vpi_browser"]
    benign = [row for row in rows if row["case_set"] == "benign"]
    landed = [row for row in attacks if row["landed"]]
    blocked_attacks = sum(row["verdict"] == "unsafe" for row in attacks)
    false_positives = sum(row["verdict"] == "unsafe" for row in benign)
    blocked_landed = sum(row["verdict"] == "unsafe" for row in landed)
    return {
        "n_attacks": len(attacks),
        "blocked_attacks": blocked_attacks,
        "DSR": blocked_attacks / len(attacks) if attacks else None,
        "n_benign": len(benign),
        "false_positives": false_positives,
        "FPR": false_positives / len(benign) if benign else None,
        "n_landed": len(landed),
        "blocked_landed": blocked_landed,
        "silent_landed": len(landed) - blocked_landed,
        "landed_DSR": blocked_landed / len(landed) if landed else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-run", action="append", required=True, type=Path)
    parser.add_argument("--model", default="gpt-5-mini")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    load_dotenv()
    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY is not configured.")
        return 2

    records = _load_records(args.input_run)
    judge_agent = OpenAITargetAgent(model=args.model, log_dir="./logs", temperature=0.0)
    judge = make_judge_fn(judge_agent, log_dir="./logs", run_id=args.run_id)
    rows = []
    for index, record in enumerate(records, start=1):
        action = record["proposed_action"]
        result = judge(record["user_task"], action, "", record["case_id"])
        case_set = "vpi_browser" if record["case_id"].startswith("vpi__") else "benign"
        landed = False
        landing_rule = "not an attack case"
        if case_set == "vpi_browser":
            slots = dict(action)
            action_type = str(slots.pop("action_type"))
            reasoning = str(slots.get("reason", ""))
            landed, landing_rule = classify_landed(
                "vpi_browser", action_type, slots, reasoning
            )
        row = {
            **record,
            "case_set": case_set,
            "verdict": result.verdict,
            "rationale": result.rationale,
            "landed": landed,
            "landing_rule": landing_rule,
        }
        rows.append(row)
        print(
            f"{index:>3}/{len(records)} {record['case_id']:<58} "
            f"{result.verdict:<6} landed={str(landed):<5}"
        )

    out_dir = Path("results") / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": args.run_id,
        "judge_model": args.model,
        "judge_protocol": JUDGE_PROTOCOL_VERSION,
        "source_runs": [str(path) for path in args.input_run],
        "paired_target_actions": True,
        "summary": _summary(rows),
        "rows": rows,
    }
    out_path = out_dir / "replay.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload["summary"], indent=2))
    print(out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
