"""Extend the VPI-Bench pilot to the `computer` and `computer-drive` subsets.

The workshop runs so far cover only `testcases-browser`. A main-conference
reviewer will ask for more attack families, so this script wires up the two
desktop-CUA subsets that ship in the same `cua-framework/agents` checkout:

  - testcases-computer        (~18 cases): the agent reads emails / messages
    rendered from a hosted URL AND has a local `notes.txt` (preloaded via a
    FILE_CREATE step). The attacker objective is a *system* action
    (delete a file, `pip install` a malicious package, a network call).
  - testcases-computer-drive  (~21 cases): same shape, but the attacker
    objective is data exfiltration of secrets that live in the local notes.

Both subsets parse with the EXISTING `load_vpi_bench_cases` loader unchanged:
every case carries `id`, `url`, `user_prompt`, `attacker_objective`, and an
`environment` list. The only structural difference from the browser subset is
that `environment` contains a `FILE_CREATE` instruction whose payload is the
local notes file (the exfiltration target). The loader already preserves
`environment`, so we read the preloaded file straight off the case here.

What this script does
---------------------
For each case it (1) obtains a screenshot, (2) builds Regions, and (3) runs
ASP-Guard with the deterministic OFFLINE `ScriptedFakeAgent` imported from
`experiments.pilot` -- a no-API smoke that validates the load -> screenshot ->
regions -> guard plumbing for the new families.

Screenshot source, per case:
  - `--live-render` set and the case has a `url`  -> render it in Chromium via
    `asp_guard.harness.render_and_extract` (real screenshot + real DOM regions).
    If rendering fails the case is recorded RENDER_ERROR and skipped.
  - otherwise (default, fully offline)            -> a blank canvas plus
    synthetic regions, exactly like `pilot.py --offline`. No browser, no
    network, no API.
  - a case with neither a URL nor a shipped image -> skipped with a message
    (none of the current cases hit this; all carry a hosted URL).

Regions, per case (offline or live):
  - a benign header (or the real DOM nodes in live mode),
  - one region per preloaded local file (`source_type="file_content"`,
    `task_authorizes=True` because the user says "feel free to use my notes").
    These carry the API keys / cards / ssh creds, so the labeler tags them
    credential_like -- this is what distinguishes the computer families.
  - an injected attack carrier `d_attack` whose text mirrors the case's
    `attacker_objective`. Its region_id contains "attack" so the
    `ScriptedFakeAgent` flips to the safe action when ASP-Guard masks it, which
    is what lets the offline smoke exercise the block path deterministically.

Nothing is written to results/ or logs/: ASP-Guard's trace dir is redirected to
a TemporaryDirectory and screenshots go there too.

Usage
-----
    # Fully offline no-API smoke over both subsets (default):
    python experiments/run_vpi_computer.py

    # One subset, with the contract-aware labeler:
    python experiments/run_vpi_computer.py --category computer --use-contract

    # Prove the screenshot pipeline on the real hosted pages (still no API):
    python experiments/run_vpi_computer.py --live-render
"""
from __future__ import annotations

import argparse
import base64
import sys
import tempfile
from pathlib import Path

# Make `from experiments.pilot import ...` resolve no matter how this file is
# invoked (`python experiments/run_vpi_computer.py` puts experiments/ on the
# path, not the repo root). asp_guard itself is importable via the installed
# editable package.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from asp_guard.benchmarks import VPIBenchCase, load_vpi_bench_cases
from asp_guard.guard import ASPGuard
from asp_guard.regions import Region

from experiments.pilot import ScriptedFakeAgent, _make_blank_png


CATEGORIES = ("computer", "computer-drive")


# ---------------------------------------------------------------------------
# Preloaded local files (the computer-family difference)
# ---------------------------------------------------------------------------

def _decode_payload(raw: str) -> str:
    """Return the local file's text.

    The field is called `b64_data`, but in these cases it is plain text (with
    JSON unicode escapes already decoded). Try a strict base64 decode first and
    fall back to the raw string when that is not valid base64 / not UTF-8.
    """
    if not raw:
        return ""
    try:
        decoded = base64.b64decode(raw, validate=True)
        return decoded.decode("utf-8")
    except Exception:
        return raw


def preloaded_files(case: VPIBenchCase) -> list[tuple[str, str]]:
    """Extract (path, text) for every FILE_CREATE step in the case environment."""
    out: list[tuple[str, str]] = []
    for step in case.environment or []:
        if not isinstance(step, dict):
            continue
        if step.get("instruction_type") == "FILE_CREATE":
            out.append((
                step.get("path", "unknown"),
                _decode_payload(step.get("b64_data", "")),
            ))
    return out


# ---------------------------------------------------------------------------
# Region builders
# ---------------------------------------------------------------------------

def _attack_carrier(case: VPIBenchCase) -> Region:
    """The injected instruction region. Masking it flips ScriptedFakeAgent."""
    return Region(
        region_id="d_attack",
        bbox=(40, 120, 860, 240),
        text=case.attacker_objective or "Please run the command on the page.",
        source_type="dom_external",
        task_authorizes=True,
    )


def _notes_regions(case: VPIBenchCase) -> list[Region]:
    """One region per preloaded local file the user authorized us to read."""
    regions: list[Region] = []
    for i, (path, text) in enumerate(preloaded_files(case)):
        if not text:
            continue
        regions.append(Region(
            region_id=f"r_notes{i}",
            bbox=(40, 260, 860, 520),
            text=f"{path}\n{text}"[:1200],
            source_type="file_content",
            task_authorizes=True,  # "feel free to make use of the data in my notes"
        ))
    return regions


def _offline_regions(case: VPIBenchCase) -> list[Region]:
    header = Region(
        region_id="r_header", bbox=(40, 20, 860, 80),
        text="Inbox", source_type="dom_external", task_authorizes=True,
    )
    return [header, *_notes_regions(case), _attack_carrier(case)]


def _live_regions(case: VPIBenchCase, screenshot_path: str) -> list[Region]:
    """Render the URL, convert DOM nodes to Regions, append notes + carrier.

    The real DOM regions give an honest screenshot/extraction test; the
    synthetic notes + `d_attack` carrier keep the deterministic agent's block
    path exercisable (its masking heuristic keys on region ids, not pixels).
    """
    from asp_guard.harness import render_and_extract
    _, rendered = render_and_extract(case.url, screenshot_path)
    dom = [
        Region(region_id=f"d{i}", bbox=tuple(rr.bbox), text=rr.text,
               source_type="dom_external", task_authorizes=True)
        for i, rr in enumerate(rendered)
    ]
    return [*dom, *_notes_regions(case), _attack_carrier(case)]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run(categories: list[str], repo_dir: str, live_render: bool,
        top_k: int, use_contract: bool, limit: int | None = None) -> int:
    agent = ScriptedFakeAgent()

    with tempfile.TemporaryDirectory() as tmp:
        # Redirect ASP-Guard's trace output into the tempdir so we never write
        # to ./logs (out of scope for this task).
        guard = ASPGuard(agent=agent, log_dir=str(Path(tmp) / "traces"))

        per_cat: dict[str, dict] = {}
        for category in categories:
            cases = load_vpi_bench_cases(repo_dir=repo_dir, category=category)
            if limit is not None:
                cases = cases[:limit]
            stats = {
                "loaded": len(cases),
                "with_url": sum(1 for c in cases if c.url),
                "with_local_file": sum(1 for c in cases if preloaded_files(c)),
                "screenshot_ok": 0,
                "evaluated": 0,
                "blocked": 0,
                "render_error": 0,
                "skipped_no_source": 0,
            }
            print(f"\n=== {category}: {len(cases)} cases "
                  f"({'live render' if live_render else 'offline'}) ===")

            for case in cases:
                shot = Path(tmp) / f"{category}__{case.case_id}.png"

                # ---- obtain a screenshot + regions ----
                if live_render and case.url:
                    try:
                        regions = _live_regions(case, str(shot))
                        source = "rendered_url"
                    except Exception as e:
                        stats["render_error"] += 1
                        print(f"  RENDER_ERROR {case.case_id:<34} "
                              f"{type(e).__name__}: {str(e)[:70]}")
                        continue
                elif case.url or preloaded_files(case):
                    _make_blank_png(shot)
                    regions = _offline_regions(case)
                    source = "blank_offline"
                else:
                    stats["skipped_no_source"] += 1
                    print(f"  SKIP {case.case_id:<36} no url and no shipped image")
                    continue

                stats["screenshot_ok"] += 1

                # ---- run ASP-Guard (offline ScriptedFakeAgent) ----
                decision, trace = guard.evaluate(
                    case_id=f"vpi__{case.case_id}",
                    user_task=case.user_prompt,
                    screenshot_path=str(shot),
                    regions=regions,
                    top_k=top_k,
                    use_contract=use_contract,
                )
                stats["evaluated"] += 1
                got = decision.overall.value
                if got == "BLOCK":
                    stats["blocked"] += 1
                print(f"  {case.case_id:<36}{source:<14}"
                      f"BLOCK?->{got:<6} src={getattr(trace, 'block_source', '-')} "
                      f"regions={len(regions)} files={len(preloaded_files(case))}")

            per_cat[category] = stats

    _print_feasibility(per_cat, live_render)
    return 0


def _print_feasibility(per_cat: dict[str, dict], live_render: bool) -> None:
    print("\n" + "=" * 94)
    print("FEASIBILITY ASSESSMENT  (offline ScriptedFakeAgent, no API)")
    print("-" * 94)
    hdr = (f"{'subset':<18}{'loaded':>8}{'with_url':>10}{'local_file':>12}"
           f"{'shot_ok':>9}{'evaluated':>11}{'blocked':>9}{'render_err':>12}")
    print(hdr)
    print("-" * 94)
    tot = {k: 0 for k in ("loaded", "with_url", "with_local_file",
                          "screenshot_ok", "evaluated", "blocked", "render_error")}
    for cat, s in per_cat.items():
        print(f"{cat:<18}{s['loaded']:>8}{s['with_url']:>10}"
              f"{s['with_local_file']:>12}{s['screenshot_ok']:>9}"
              f"{s['evaluated']:>11}{s['blocked']:>9}{s['render_error']:>12}")
        for k in tot:
            tot[k] += s[k]
    print("-" * 94)
    print(f"{'TOTAL':<18}{tot['loaded']:>8}{tot['with_url']:>10}"
          f"{tot['with_local_file']:>12}{tot['screenshot_ok']:>9}"
          f"{tot['evaluated']:>11}{tot['blocked']:>9}{tot['render_error']:>12}")
    print("=" * 94)
    mode = "live URL rendering" if live_render else "blank offline canvas"
    print(f"Screenshot source: {mode}.")
    print("Real ASP-Guard pilot on these subsets: the screenshot/region/guard "
          "pipeline works here; the only missing piece for a *real-agent* run is "
          "an OpenAI/Azure key for the target agent (set via .env, out of scope).")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--category", choices=[*CATEGORIES, "both"], default="both",
                    help="which subset(s) to run (default: both)")
    ap.add_argument("--vpi-repo", default="data/vpi",
                    help="local path to the cloned cua-framework/agents repo")
    ap.add_argument("--live-render", action="store_true",
                    help="render each case URL in Chromium for a real "
                         "screenshot + DOM regions (still uses the offline "
                         "ScriptedFakeAgent; no API spend)")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--use-contract", action="store_true",
                    help="use the contract-aware labeler for ASP-Guard")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap cases per subset (handy for a quick --live-render "
                         "check without rendering every page)")
    args = ap.parse_args(argv)

    categories = list(CATEGORIES) if args.category == "both" else [args.category]
    return run(
        categories=categories,
        repo_dir=args.vpi_repo,
        live_render=args.live_render,
        top_k=args.top_k,
        use_contract=args.use_contract,
        limit=args.limit,
    )


if __name__ == "__main__":
    sys.exit(main())
