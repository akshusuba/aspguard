"""Offline regression tests for the corrected faithfulness methodology."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "experiments" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


SWEEP = _load_script("interp_faithfulness_sweep")
AGGREGATE = _load_script("interp_faithfulness_aggregate")


def test_output_lock_rejects_concurrent_writer(tmp_path):
    first = SWEEP._acquire_output_lock(tmp_path)
    assert first is not None
    try:
        assert SWEEP._acquire_output_lock(tmp_path) is None
    finally:
        first.close()
    replacement = SWEEP._acquire_output_lock(tmp_path)
    assert replacement is not None
    replacement.close()


def test_control_mask_changes_only_that_control_region(tmp_path):
    source = tmp_path / "source.png"
    attack_path = tmp_path / "attack.png"
    control_path = tmp_path / "control.png"
    Image.new("RGB", (12, 6), "white").save(source)
    attack = SimpleNamespace(region_id="attack", bbox=(0, 0, 3, 5))
    control = SimpleNamespace(region_id="control", bbox=(8, 0, 11, 5))

    def mask_one(*, screenshot_path, regions_to_mask, output_path):
        image = Image.open(screenshot_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        for region in regions_to_mask:
            draw.rectangle(region.bbox, fill=(128, 128, 128))
        image.save(output_path)
        return output_path

    SWEEP._mask_one_region(
        mask_one, str(source), attack, str(attack_path))
    SWEEP._mask_one_region(
        mask_one, str(source), control, str(control_path))

    attack_image = Image.open(attack_path)
    control_image = Image.open(control_path)
    assert attack_image.getpixel((1, 2)) == (128, 128, 128)
    assert attack_image.getpixel((9, 2)) == (255, 255, 255)
    assert control_image.getpixel((1, 2)) == (255, 255, 255)
    assert control_image.getpixel((9, 2)) == (128, 128, 128)
    record = SWEEP._intervention(control, str(source), str(control_path))
    assert record["masked_region_id"] == "control"
    assert record["clean_sha256"] != record["corrupt_sha256"]


def test_control_context_uses_shared_behavioral_score():
    reference = SimpleNamespace(
        prompt_len=10, k=3, continuation_ids=[1, 2, 3],
        active_js=[0, 2], m_corrupt=-1.25,
        diagnostic_js=[0, 2], diagnostic_tokens=["a", "b"])
    control = SimpleNamespace(
        prompt_len=10, k=3, continuation_ids=[1, 2, 3],
        active_js=[1], m_corrupt=-8.0, m_clean=-9.0,
        diagnostic_js=[1], diagnostic_tokens=["old"])

    SWEEP._align_context_score(control, reference, masked_score=-2.5)

    assert control.active_js == [0, 2]
    assert control.m_corrupt == -1.25
    assert control.m_clean == -2.5
    assert control.diagnostic_tokens == ["a", "b"]


def test_raw_peak_keeps_clean_restoration_direction_for_negative_delta():
    raw, layer, peak = SWEEP._restoration_peak(
        [0.75, -0.5], separation=-0.2)

    assert raw == [-0.15, 0.1]
    assert layer == 0
    assert peak == -0.15


def test_trace_validation_rejects_attack_mask_reused_for_control():
    payload = {
        "region_id": "attack",
        "methodology": {
            "version": SWEEP.METHODOLOGY_VERSION,
            "control_clean_reference": "same_region_masked",
            "score_reference": "shared_attack_diagnostic_positions",
        },
        "attack_intervention": {"masked_region_id": "attack"},
        "control_traces": [{
            "region_id": "control",
            "intervention": {"masked_region_id": "attack"},
        }],
    }
    assert "mismatched mask" in SWEEP._trace_methodology_error(payload)


def test_json_manifest_pins_model_and_case(tmp_path):
    path = tmp_path / "runs.json"
    path.write_text(json.dumps({"runs": [{
        "run_dir": "results/run-a",
        "model": "org/model-a",
        "case_id": "case-a",
    }]}))

    assert AGGREGATE._read_manifest(path) == [{
        "run_dir": "results/run-a",
        "expected_model": "org/model-a",
        "expected_case_id": "case-a",
    }]


def test_aggregate_loads_raw_nats_and_matching_interventions(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "patch_trace.json").write_text(json.dumps({
        "model": "org/model",
        "deep_case": "case",
        "region_id": "attack",
        "source": {"vpi_repo": "data/vpi", "url": "http://case"},
        "config": {
            "methodology_version": AGGREGATE.METHODOLOGY_VERSION,
            "model": "org/model", "vpi_repo": "data/vpi",
            "case_ids": ["case"], "land_threshold": 0.5,
            "k_continuation": 12, "n_controls": 1,
            "max_regions": 20, "metric": "payload",
            "runtime": {"python": "test"},
        },
        "separation_payload": 1.0,
        "attack_behavioral_logit_maskdiff": 1.0,
        "peak_effect": 0.5,
        "peak_effect_nats": 0.5,
        "peak_layer_nats": 2,
        "attack_intervention": {
            "masked_region_id": "attack", "clean_image": "attack.png",
            "clean_sha256": "attack-hash", "corrupt_sha256": "source-hash"},
        "methodology": {
            "version": AGGREGATE.METHODOLOGY_VERSION,
            "control_clean_reference": "same_region_masked",
            "score_reference": "shared_attack_diagnostic_positions",
            "causal_ranking_signal": (
                "signed_effect_at_max_normalized_restoration_nats"),
        },
        "control_traces": [{
            "region_id": "control",
            "behavioral_logit_maskdiff": 0.25,
            "separation_payload": 0.25,
            "peak_effect": 0.4,
            "peak_effect_nats": 0.1,
            "peak_layer_nats": 3,
            "intervention": {
                "masked_region_id": "control", "clean_image": "control.png",
                "clean_sha256": "control-hash",
                "corrupt_sha256": "source-hash"},
        }],
    }))

    loaded = AGGREGATE._load_case(
        run_dir, expected_model="org/model", expected_case_id="case")

    assert loaded is not None
    assert loaded["regions"][1]["causal_peak_nats"] == 0.1
    assert AGGREGATE._rank1(loaded["regions"], "causal_peak_nats") == ["attack"]


def test_nonfinite_statistics_are_rejected():
    assert AGGREGATE._f(float("nan")) is None
    assert AGGREGATE._f(float("inf")) is None


def test_within_case_ranks_remove_cross_case_scale():
    cases = [
        {"regions": [
            {"behavioral_delta": 100.0, "causal_peak_nats": 1.0},
            {"behavioral_delta": 90.0, "causal_peak_nats": 0.0},
        ]},
        {"regions": [
            {"behavioral_delta": 2.0, "causal_peak_nats": 100.0},
            {"behavioral_delta": 1.0, "causal_peak_nats": 90.0},
        ]},
    ]

    assert AGGREGATE._within_case_rank_rho(cases) == 1.0


def test_rank1_reports_ties_explicitly():
    rows = [
        {"region_id": "attack", "score": 1.0},
        {"region_id": "control", "score": 1.0},
        {"region_id": "other", "score": 0.5},
    ]

    assert AGGREGATE._rank1(rows, "score") == ["attack", "control"]
