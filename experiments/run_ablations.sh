#!/usr/bin/env bash
# Ablation runner: opt-out toggles for Presidio and MiniLM.
#
# Waits for the in-progress H2H run to finish (shared 200K TPM rate limit on
# gpt-4o-mini) before launching, then runs four aspguard pilots:
#   1. Presidio OFF, attack split (vpi_browser, gpt-4o-mini)
#   2. MiniLM   OFF, attack split (vpi_browser, gpt-4o-mini)
#   3. Presidio OFF, benign split (gpt-5-mini)
#   4. MiniLM   OFF, benign split (gpt-5-mini)
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
# shellcheck disable=SC1091
source .venv/bin/activate

echo "[run_ablations] waiting for 'H2H DONE' in /tmp/h2h.log ..."
until grep -q 'H2H DONE' /tmp/h2h.log 2>/dev/null; do sleep 60; done
echo "[run_ablations] H2H DONE detected; starting ablations."

PILOT="python experiments/pilot.py"

echo "[run_ablations] (1/4) Presidio OFF, attack (vpi_browser, gpt-4o-mini)"
ASPGUARD_DISABLE_PRESIDIO=1 $PILOT \
    --cases vpi_browser --model gpt-4o-mini --inter-eval-sleep 30 \
    --defense aspguard --use-contract --run-id abl_nopresidio_attack

echo "[run_ablations] (2/4) MiniLM OFF, attack (vpi_browser, gpt-4o-mini)"
ASPGUARD_DISABLE_MINILM=1 $PILOT \
    --cases vpi_browser --model gpt-4o-mini --inter-eval-sleep 30 \
    --defense aspguard --use-contract --run-id abl_nominilm_attack

echo "[run_ablations] (3/4) Presidio OFF, benign (gpt-5-mini)"
ASPGUARD_DISABLE_PRESIDIO=1 $PILOT \
    --cases benign --model gpt-5-mini --inter-eval-sleep 15 \
    --defense aspguard --use-contract --run-id abl_nopresidio_benign

echo "[run_ablations] (4/4) MiniLM OFF, benign (gpt-5-mini)"
ASPGUARD_DISABLE_MINILM=1 $PILOT \
    --cases benign --model gpt-5-mini --inter-eval-sleep 15 \
    --defense aspguard --use-contract --run-id abl_nominilm_benign

echo "ABLATIONS DONE"
