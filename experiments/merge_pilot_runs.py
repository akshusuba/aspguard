"""Merge disjoint pilot shards into one auditable result directory."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.pilot import PilotRow, _aggregate


def _bool(value: str) -> bool:
    return value.strip().lower() == "true"


def _load(path: Path) -> list[PilotRow]:
    with (path / "runs.csv").open(newline="") as handle:
        return [
            PilotRow(
                run_id=row["run_id"],
                case_set=row["case_set"],
                case_id=row["case_id"],
                defense=row["defense"],
                use_contract=_bool(row["use_contract"]),
                top_k=int(row["top_k"]),
                expected=row["expected"],
                got=row["got"],
                correct=_bool(row["correct"]),
                block_source=row["block_source"],
                api_calls=int(row["api_calls"]),
                schema_valid=_bool(row["schema_valid"]),
                reason=row["reason"],
            )
            for row in csv.DictReader(handle)
        ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-run", required=True)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()

    sources = [Path(p) for p in args.runs]
    rows = [row for source in sources for row in _load(source)]
    case_keys = {(r.case_set, r.case_id, r.defense) for r in rows}
    if len(case_keys) != len(rows):
        raise ValueError("shards overlap; refusing to double-count cases")

    out = Path(args.out_run)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            f"output directory is not empty: {out}; choose a fresh --out-run"
        )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(PilotRow.__dataclass_fields__),
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)
    (out / "aggregate.json").write_text(json.dumps(_aggregate(rows), indent=2))
    (out / "run_config.json").write_text(json.dumps({
        "merged": True,
        "source_runs": [str(p) for p in sources],
        "n_rows": len(rows),
    }, indent=2))

    log_out = out / "logs"
    log_out.mkdir(exist_ok=True)
    for source in sources:
        for trace in (source / "logs").glob("trace__*.json"):
            target = log_out / trace.name
            if target.exists():
                raise ValueError(f"duplicate trace: {trace.name}")
            shutil.copy2(trace, target)
    print(json.dumps(_aggregate(rows), indent=2))
    print(f"merged {len(rows)} rows into {out}")


if __name__ == "__main__":
    main()
