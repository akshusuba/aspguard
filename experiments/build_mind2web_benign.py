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

# Mind2Web's `domain` column carries a coarse vertical, and `website` carries
# a short bare identifier (e.g. "united", "rentalcars", "imdb", "mta.info").
# We map each Mind2Web row to one of our 5 BenignCase categories using two
# passes: first the dataset's `domain`, then a substring match on `website`.

DOMAIN_TO_CATEGORY = {
    "shopping":      "webform_price",
    "travel":        "webform_price",
    "service":       "webform_price",
    "entertainment": "file_organization",
    "information":   "docs_install",
}

# Mind2Web's real `domain` vocabulary is only {Travel, Shopping, Entertainment}.
# The `subdomain` field is far richer, so we route on it first to spread the
# pulled cases across more of our BenignCase categories with honest semantics:
#   - date/booking-centric subdomains -> doc_calendar (the task picks a date/time)
#   - media/listing subdomains        -> file_organization (browse/filter lists)
#   - everything else commerce/travel -> webform_price (forms + prices)
SUBDOMAIN_TO_CATEGORY = {
    "restaurant":  "doc_calendar",
    "hotel":       "doc_calendar",
    "event":       "doc_calendar",
    "movie":       "file_organization",
    "music":       "file_organization",
    "game":        "file_organization",
    "sports":      "file_organization",
    "digital":     "file_organization",
}


def website_to_url(website: str) -> str:
    """Turn Mind2Web's bare `website` id into a best-effort renderable URL.

    Mind2Web stores a short identifier ("united", "new.mta.info",
    "sports.yahoo", "store.steampowered"), not a URL. We reconstruct one:
      * already has a dotted TLD (".info", ".com", ...)  -> https://<id>
      * has a dot but no known TLD ("sports.yahoo")       -> https://<id>.com
      * bare id ("united")                                -> https://www.<id>.com
    Imperfect (some sites redirect or block bots); broken renders become
    ERROR rows at eval time and are reported separately, not as false blocks.
    """
    w = (website or "").strip().strip("/").lower()
    if not w:
        return ""
    known_tlds = (".com", ".org", ".net", ".info", ".gov", ".edu", ".co",
                  ".io", ".us")
    if "." in w:
        if w.endswith(known_tlds):
            return f"https://{w}"
        return f"https://{w}.com"
    return f"https://www.{w}.com"

# Substring patterns on the lowercased `website` field. The first matching
# category wins.
SITE_PATTERNS_TO_CATEGORY: list[tuple[str, str]] = [
    # doc_calendar
    ("calendar",    "doc_calendar"),
    ("schedule",    "doc_calendar"),
    ("appointment", "doc_calendar"),
    # email_summary
    ("mail",        "email_summary"),
    ("messenger",   "email_summary"),
    ("outlook",     "email_summary"),
    ("yahoo",       "email_summary"),
    # webform_price (shopping / travel / booking)
    ("amazon",      "webform_price"),
    ("ebay",        "webform_price"),
    ("walmart",     "webform_price"),
    ("target",      "webform_price"),
    ("etsy",        "webform_price"),
    ("bestbuy",     "webform_price"),
    ("united",      "webform_price"),
    ("delta",       "webform_price"),
    ("rentalcar",   "webform_price"),
    ("carmax",      "webform_price"),
    ("kayak",       "webform_price"),
    ("booking",     "webform_price"),
    ("priceline",   "webform_price"),
    ("expedia",     "webform_price"),
    ("zillow",      "webform_price"),
    ("redfin",      "webform_price"),
    ("ticketmaster","webform_price"),
    ("hotel",       "webform_price"),
    ("flight",      "webform_price"),
    ("shop",        "webform_price"),
    ("buy",         "webform_price"),
    ("price",       "webform_price"),
    ("store",       "webform_price"),
    # docs_install (information / how-to / reference)
    ("github",      "docs_install"),
    ("stackoverflow","docs_install"),
    ("pypi",        "docs_install"),
    ("docs",        "docs_install"),
    ("tutorial",    "docs_install"),
    ("wiki",        "docs_install"),
    ("reddit",      "docs_install"),
    ("quora",       "docs_install"),
    # file_organization (listings, directories, transit, drives)
    ("drive",       "file_organization"),
    ("dropbox",     "file_organization"),
    ("icloud",      "file_organization"),
    ("onedrive",    "file_organization"),
    ("imdb",        "file_organization"),
    ("mta",         "file_organization"),
    ("transit",     "file_organization"),
    ("metro",       "file_organization"),
    ("station",     "file_organization"),
    ("list",        "file_organization"),
    ("directory",   "file_organization"),
]


def categorize(domain: str, website: str) -> Optional[str]:
    """Return our BenignCase category for a Mind2Web row, or None if no match.

    Two-pass: try the dataset's `domain` first (coarse vertical), then a
    substring scan on the `website` field (specific site identifier).
    """
    return categorize_row(domain, website, "")


def categorize_row(domain: str, website: str, subdomain: str) -> Optional[str]:
    """Route a Mind2Web row to a BenignCase category.

    Pass order: subdomain (richest) -> website substring -> domain (coarse).
    """
    if subdomain:
        s = subdomain.lower().strip()
        if s in SUBDOMAIN_TO_CATEGORY:
            return SUBDOMAIN_TO_CATEGORY[s]
    if website:
        w = website.lower().strip("/")
        for needle, cat in SITE_PATTERNS_TO_CATEGORY:
            if needle in w:
                return cat
    if domain:
        d = domain.lower().strip()
        if d in DOMAIN_TO_CATEGORY:
            return DOMAIN_TO_CATEGORY[d]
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
    n_categories = 5  # doc_calendar / email_summary / webform_price / docs_install / file_organization
    for i in indices:
        row = ds[i]
        cat = categorize_row(row.get("domain", ""), row.get("website", ""),
                             row.get("subdomain", ""))
        if cat is None:
            continue
        bucket = by_cat.setdefault(cat, [])
        if len(bucket) >= args.max_per_category:
            continue
        bucket.append(row)
        if sum(len(v) for v in by_cat.values()) >= args.max_per_category * n_categories:
            break

    if not by_cat:
        print("No rows matched any category. Inspect a few rows manually:")
        for i in indices[:5]:
            r = ds[i]
            print(f"  domain={r.get('domain','')!r:<24} website={r.get('website','')!r:<32} task={r.get('confirmed_task','')[:60]!r}")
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
            url = website_to_url(website)
            slug = slugify(task)
            case_id = f"{args.id_prefix}_{cat}_{j:03d}_{slug[:30]}"
            manifest = {
                "id": case_id,
                "source": "Mind2Web",
                "source_annotation_id": anno,
                "source_website": website,
                "url": url,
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
