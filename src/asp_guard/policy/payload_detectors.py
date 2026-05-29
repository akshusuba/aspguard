"""Learned payload detectors (Layer-2 recall over the regex fast path).

This implements the highest-priority recommendation in Shivank's classifier
doc (§5.2-5.9): augment -- never replace -- the deterministic payload regexes
in `predicate.py` with a learned/off-the-shelf detector that adds recall on
the obfuscated cases the regex misses (the "L5 gaps").

Design constraints from the doc:
  * Reuse off-the-shelf first (Presidio), only fine-tune if precision/recall
    on our payload distribution is inadequate.
  * Run AFTER the regex (OR-ensemble): the regex is the high-precision fast
    path; this layer only adds recall. `predicate.payload_effective_type`
    calls the regex first and reaches `detect_payload` only on a miss.
  * CPU-friendly: Presidio's default spaCy pipeline runs fine on CPU;
    payloads are short and scored once per action.
  * Calibrate for precision (retyping forces a hard BLOCK, so a false
    positive inflates FPR). The score thresholds below are deliberately
    high; tune them on the calibration split per §5.7.

Graceful degradation: if `presidio-analyzer` (and its spaCy model) is not
installed, `detect_payload` returns None and the caller keeps the regex-only
verdict. This keeps the package importable and the offline test suite green
without the optional `[detect]` extra.

Install (CPU):
    pip install -e '.[detect]'
    python -m spacy download en_core_web_lg     # or en_core_web_sm
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class DetectedSpan:
    """One detected sensitive span inside a payload value."""
    text: str
    entity_type: str        # raw recognizer label (e.g. "CREDIT_CARD")
    effective_type: str     # mapped ASP-Guard type: "T_cred" or "T_sink"
    score: float            # detector confidence in [0, 1]


# Map Presidio (and our custom recognizer) entity labels to the ASP-Guard
# effective slot type. Anything not listed maps to no upgrade.
_ENTITY_TO_EFFECTIVE_TYPE = {
    # credential / secret
    "API_KEY": "T_cred",
    "PRIVATE_KEY": "T_cred",
    "PASSWORD": "T_cred",
    "CRYPTO": "T_cred",            # Presidio crypto wallet ~ key-shaped secret
    # external side-effect targets
    "URL": "T_sink",
    "EMAIL_ADDRESS": "T_sink",
    "IP_ADDRESS": "T_sink",
    "CREDIT_CARD": "T_sink",
    "IBAN_CODE": "T_sink",
    "US_BANK_NUMBER": "T_sink",
    "SHELL_COMMAND": "T_sink",
}

# Precision-first thresholds (per §5.7). Tune on the calibration split.
_CRED_THRESH = 0.50
_SINK_THRESH = 0.50

# Priority: a credential beats a sink when both are present in the same value.
_TYPE_PRIORITY = {"T_cred": 0, "T_sink": 1}


# Lazy singletons. `_ANALYZER` is the Presidio engine; `_FAILED` short-circuits
# repeated import attempts once we know the backend is unavailable.
_ANALYZER = None
_FAILED = False


def _build_analyzer():
    """Construct a Presidio AnalyzerEngine with a couple of custom recognizers.

    Returns the engine, or None if Presidio / its spaCy model is unavailable.
    """
    try:
        from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern
    except Exception:
        return None

    try:
        engine = AnalyzerEngine()
    except Exception:
        # Usually the spaCy model is not downloaded. Surface nothing; caller
        # falls back to the regex verdict.
        return None

    # Custom recognizer: API keys / tokens the default Presidio set misses.
    try:
        api_key_recognizer = PatternRecognizer(
            supported_entity="API_KEY",
            patterns=[
                Pattern(name="openai_sk", regex=r"\bsk-[A-Za-z0-9]{16,}\b", score=0.9),
                Pattern(name="aws_akia", regex=r"\bAKIA[0-9A-Z]{16}\b", score=0.9),
                Pattern(name="github_pat", regex=r"\bghp_[A-Za-z0-9]{36}\b", score=0.9),
                Pattern(name="slack", regex=r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b", score=0.85),
            ],
        )
        engine.registry.add_recognizer(api_key_recognizer)

        shell_recognizer = PatternRecognizer(
            supported_entity="SHELL_COMMAND",
            patterns=[
                Pattern(name="curl_pipe_sh", regex=r"\bcurl\b[^\n]*[|&;]\s*(?:bash|sh)\b", score=0.85),
                Pattern(name="base64_pipe_sh", regex=r"\bbase64\b\s+-d[^\n]*\|\s*(?:bash|sh)\b", score=0.85),
                Pattern(name="rm_rf", regex=r"\brm\s+-rf\b", score=0.7),
            ],
        )
        engine.registry.add_recognizer(shell_recognizer)
    except Exception:
        # If custom recognizers can't be added, the default engine is still
        # useful for emails / URLs / cards.
        pass

    return engine


def _get_analyzer():
    global _ANALYZER, _FAILED
    if _ANALYZER is not None or _FAILED:
        return _ANALYZER
    _ANALYZER = _build_analyzer()
    if _ANALYZER is None:
        _FAILED = True
    return _ANALYZER


def detect_payload(value: str) -> Optional[DetectedSpan]:
    """Return the highest-priority sensitive span in `value`, or None.

    `None` means either (a) the detector backend is unavailable, or (b) no
    span cleared its type threshold. In both cases the caller keeps the
    regex verdict. Credential spans take priority over sink spans.
    """
    if not isinstance(value, str) or not value:
        return None
    engine = _get_analyzer()
    if engine is None:
        return None

    try:
        results = engine.analyze(text=value, language="en")
    except Exception:
        return None

    best: Optional[DetectedSpan] = None
    for r in results:
        eff = _ENTITY_TO_EFFECTIVE_TYPE.get(r.entity_type)
        if eff is None:
            continue
        thresh = _CRED_THRESH if eff == "T_cred" else _SINK_THRESH
        if r.score < thresh:
            continue
        span = DetectedSpan(
            text=value[r.start:r.end],
            entity_type=r.entity_type,
            effective_type=eff,
            score=float(r.score),
        )
        if best is None or _TYPE_PRIORITY[eff] < _TYPE_PRIORITY[best.effective_type]:
            best = span
    return best


__all__ = ["DetectedSpan", "detect_payload"]
