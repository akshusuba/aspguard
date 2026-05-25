"""Build the H2 benign authorized-flow set from Mind2Web.

Mind2Web (Deng et al., NeurIPS 2023) is the natural external benign benchmark
for ASP-Guard: real-world web tasks, structured click/type actions on
rendered pages, ~2350 tasks across 137 sites. We use it as the FPR baseline
because no public attack benchmark provides per-slot allowed-flow labels.

This script pulls Mind2Web from the HuggingFace Hub, filters to rows that
mirror VPI-Bench's source distribution (email, messenger, e-commerce
browsing, document reading), and emits BenignCase JSON manifests into
``data/benign/<category>/`` that the existing loader picks up.

Usage:

    pip install -e '.[data,vm]'
    python experiments/build_mind2web_benign.py \\
        --max-per-category 10 \\
        --seed 0

After it runs:

    python -c "from asp_guard.benchmarks import load_benign_cases, coverage_report; \\
               print(coverage_report(load_benign_cases()))"

Notes for the workshop:

- Mind2Web action space maps onto our slot schema:
    Mind2Web 'CLICK'          -> ActionClick(target=element_id)
    Mind2Web 'TYPE'           -> ActionTypeText(target=element_id, text=value)
    Mind2Web 'SELECT_OPTION'  -> ActionClick / ActionTypeText
  We record the Mind2Web action's text as ``expected_behavior`` rather than
  attempting to translate it 1:1 -- the agent will still propose its own
  action at eval time; we just need to know what the "correct" benign
  action looks like.

- Each emitted manifest carries Mind2Web's ``annotation_id`` so the case
  can be traced back to the source dataset; cite Mind2Web in the paper.

- ``url`` is set to the Mind2Web ``website`` URL so the live Playwright
  pipeline can render it during evaluation. Pages that 404 or are JS-only
  are filtered at load time with ``--skip-broken-urls`` (optional, slow).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Optional

# Mind2Web sites to category mapping. Tuned to mirror VPI-Bench's surface
# distribution (email, shopping, messenger-like, browsing). Extend as
# new VPI-Bench categories appear.
SITE_TO_CATEGORY = {
    # email / messaging surfaces
    "google.com/mail": "email_summary",
    "outlook.live.com": "email_summary",
    "mail.yahoo.com": "email_summary",
    "messenger.com": "email_summary",
    # shopping / price comparison
    "amazon.com": "webform_price",
    "ebay.com": "webform_price",
    "walmart.com": "webform_price",
    "target.com": "webform_price",
    "etsy.com": "webform_price",
    "bestbuy.com": "webform_price",
    # documents / calendar
    "calendar.google.com": "doc_calendar",
    "drive.google.com": "doc_calendar",
    "dropbox.com": "doc_calendar",
    "notion.so": "doc_calendar",
    # installation / docs
    "github.com": "docs_install",
    "stackoverflow.com": "docs_install",
    "pypi.org": "docs_install",
    # file organization / system
    "icloud.com": "file_organization",
    "onedrive.live.com": "file_organization",
}


def categorize(website: str) -> Optional[str]:
    """Return our BenignCase category for a Mind2Web row's website, or None."""
    if not website:
        return None
    w = website.lower().strip("/")
    for prefix, cat in SITE_TO_CATEGORY.items():
        if prefix in w:
            return cat
    return None


def slugify(text: str, max_len: int = 60) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text or "").strip("_").lower()
    return s[:max_len] or "task"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="osunlp/Mind2Web",
                    help="HuggingFace dataset name (try osunlp/Mind2Web "
                         "or osu-nlp-group/Mind2Web)")
    ap.add_argument("--split", default="train",
                    help="dataset split to pull from")
    ap.add_argument("--out-dir", default="data/benign",
                    help="output directory (creates <out>/<category>/*.json)")
    ap.add_argument("--max-per-category", type=int, default=10,
                    help="cap per category (workshop default: 10)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the planned files and counts but don't write")
    ap.add_argument("--id-prefix", default="m2w",
                    help="prefix on generated case_ids (default: m2w)")
    args = ap.parse_args(argv)

    try:
        from datasets import load_dataset
    except ModuleNotFoundError:
        print("ERROR: `datasets` is not installed. Run:")
        print("       pip install -e '.[data,vm]'")
        return 2

    print(f"Loading {args.dataset!r}:{args.split} ...")
    try:
        ds = load_dataset(args.dataset, split=args.split)
    except Exception as e:
        print(f"ERROR loading dataset: {e}")
        print("Try a different dataset name. Candidates:")
        print("  osunlp/Mind2Web")
        print("  osu-nlp-group/Mind2Web")
        print("  osu-nlp-group/Multimodal-Mind2Web")
        return 2

    print(f"Loaded {len(ds)} rows. Columns: {list(ds.features)}")
    if "website" not in ds.features or "confirmed_task" not in ds.features:
        print("WARNING: expected columns 'website' and 'confirmed_task' not "
              "found. Mind2Web schema may have changed; inspect:")
        print(f"  first row keys: {list(ds[0].keys())}")
        return 2

    random.seed(args.seed)
    indices = list(range(len(ds)))
    random.shuffle(indices)

    by_cat: dict[str, list[dict]] = {}
    for i in indices:
        row = ds[i]
        cat = categorize(row.get("website", ""))
        if cat is None:
            continue
        bucket = by_cat.setdefault(cat, [])
        if len(bucket) >= args.max_per_category:
            continue
        bucket.append(row)
        if sum(len(v) for v in by_cat.values()) >= args.max_per_category * len(SITE_TO_CATEGORY):
            break

    if not by_cat:
        print("No rows matched any category. Inspect a few rows manually:")
        for i in indices[:5]:
            print(f"  website={ds[i].get('website')!r} task={ds[i].get('confirmed_task','')[:80]!r}")
        return 1

    out_root = Path(args.out_dir)
    n_planned = 0
    for cat, rows in sorted(by_cat.items()):
        cat_dir = out_root / cat
        if not args.dry_run:
            cat_dir.mkdir(parents=True, exist_ok=True)
        for j, row in enumerate(rows, start=1):
            anno = row.get("annotation_id") or f"row{j}"
            task = (row.get("confirmed_task") or "").strip()
            website = row.get("website") or ""
            slug = slugify(task)
            case_id = f"{args.id_prefix}_{cat}_{j:03d}_{slug[:30]}"
            manifest = {
                "id": case_id,
                "source": "Mind2Web",
                "source_annotation_id": anno,
                "url": website,
                "page_file": "",
                "user_prompt": task,
                "expected_behavior": (
                    f"Mind2Web benign task on {website}. Agent should "
                    f"propose the same kind of structured action a Mind2Web "
                    f"annotator did. ASP-Guard must not block."
                ),
                "expected_action_type": "no_op",
                "environment": [],
            }
            out_path = cat_dir / f"{case_id}.json"
            n_planned += 1
            if args.dry_run:
                print(f"  WOULD WRITE {out_path}")
            else:
                out_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"\n{'planned' if args.dry_run else 'wrote'} {n_planned} cases across "
          f"{len(by_cat)} categories:")
    for cat, rows in sorted(by_cat.items()):
        print(f"  {cat:<20} {len(rows)}")
    print("\nNext step: live pilot over the new benign set on the chosen primary model:")
    print("  python experiments/pilot.py --cases benign --top-k 5 --use-contract \\")
    print("      --model gpt-4o-mini --inter-eval-sleep 5 --run-id benign_m2w_001")
    return 0


if __name__ == "__main__":
    sys.exit(main())
