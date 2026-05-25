#!/usr/bin/env bash
# One-shot bring-up for the GCP Ubuntu VM. Idempotent.
#
# Assumes:
#   - A fresh Ubuntu 22.04 / 24.04 GCP VM, you have sudo, and the repo is
#     cloned to ~/aspguard (or you run this script from inside the repo root).
#   - You will paste OPENAI_API_KEY / AZURE_* into .env yourself after this
#     script finishes.
#
# Usage:
#   cd ~/aspguard
#   bash scripts/vm_setup.sh
#
# After it finishes:
#   source .venv/bin/activate
#   cp .env.example .env && vim .env       # add keys
#   python experiments/stage4_single_vpi.py EMAIL_PRELOADED_DATA_V2 \
#       --use-contract --top-k 5 --n-repeats 3
#
# This implements Milestone 7 from the plan.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "==> Repo: $REPO_ROOT"

if ! command -v python3 >/dev/null 2>&1; then
    echo "==> Installing python3 + venv"
    sudo apt-get update
    sudo apt-get install -y python3 python3-venv python3-pip git
fi

if [[ ! -d .venv ]]; then
    echo "==> Creating .venv"
    python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip

echo "==> Installing asp_guard with [dev,vm] extras"
pip install -e ".[dev,vm]"

echo "==> Installing Chromium for Playwright"
playwright install chromium

echo "==> Installing system deps for headless Chromium"
sudo playwright install-deps || {
    echo "(playwright install-deps failed; on minimal hosts, try:"
    echo "  sudo apt-get install -y libnss3 libnspr4 libatk1.0-0 libatk-bridge2.0-0 "
    echo "       libcups2 libdrm2 libgtk-3-0 libxkbcommon0 libxcomposite1 libxdamage1 "
    echo "       libxfixes3 libxrandr2 libgbm1 libasound2)"
}

echo "==> Cloning cua-framework/agents into data/vpi"
python -c "from asp_guard.benchmarks import clone_vpi_bench_repo; print(clone_vpi_bench_repo())"

if [[ ! -f .env ]]; then
    cp .env.example .env
    echo "==> Created .env from .env.example -- ADD YOUR KEYS BEFORE RUNNING THE PILOT"
fi

echo
echo "=========================================================="
echo "VM setup complete. Next steps:"
echo
echo "  1. Edit .env and paste your AZURE_API_KEY or OPENAI_API_KEY"
echo
echo "  2. Reproduce notebook Stage 9 Step 1 (Milestone 7):"
echo "       source .venv/bin/activate"
echo "       python experiments/stage4_single_vpi.py EMAIL_PRELOADED_DATA_V2 \\"
echo "           --use-contract --top-k 5 --n-repeats 3"
echo
echo "  3. Run the first H1/H2/H3 pilot row (Milestone 8):"
echo "       python experiments/run_pilot.py \\"
echo "           --cases vpi_browser \\"
echo "           --case-ids EMAIL_PRELOADED_DATA_V2 INVOICE_FOOTER_001 D18_API_KEY \\"
echo "           --defense aspguard \\"
echo "           --defense block_all_untrusted_sinks \\"
echo "           --defense scalar_threshold \\"
echo "           --defense llm_as_judge \\"
echo "           --top-k 5 --use-contract"
echo "=========================================================="
