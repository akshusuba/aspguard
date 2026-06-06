#!/usr/bin/env bash
# Queued run of the VPI-Bench computer + computer-drive subsets (39 cases).
# Waits for the in-progress webplatform gpt-4o-mini run to finish first, so the
# two do not collide on the gpt-4o-mini 200K-TPM rate limit.
set -u
cd /home/elrarun/code/aspguard
source .venv/bin/activate

echo "waiting for webplatform run to finish..."
until [ -f results/attack_webplatform_gpt4omini/aggregate.json ]; do sleep 60; done
echo "=== webplatform done; starting computer subsets ==="

python experiments/pilot.py --cases vpi_computer \
  --defense no_defense --defense aspguard --defense causal_dominance \
  --defense block_all_untrusted_sinks --defense scalar_threshold \
  --use-contract --model gpt-4o-mini --inter-eval-sleep 20 \
  --run-id attack_computer_gpt4omini

python experiments/pilot.py --cases vpi_computer_drive \
  --defense no_defense --defense aspguard --defense causal_dominance \
  --defense block_all_untrusted_sinks --defense scalar_threshold \
  --use-contract --model gpt-4o-mini --inter-eval-sleep 20 \
  --run-id attack_computerdrive_gpt4omini

echo "=== COMPUTER SUBSETS DONE ==="
