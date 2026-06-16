"""Learned payload detectors (Layer-2 recall over the regex fast path).

This augments -- never replaces -- the deterministic payload regexes in
`predicate.py` with a learned/off-the-shelf detector that adds recall on the
obfuscated cases the regex misses (the "L5 gaps").

Design constraints:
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

import os
import re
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


# ---- URL / domain precision filter --------------------------------------
# Presidio's URL recognizer is recall-greedy: it matches the trailing part of
# bare filenames ("001.png" -> "001.pn", "script.py", "image.jpeg") as a URL
# at score ~0.50, which then retypes a benign body to T_sink and forces a hard
# BLOCK. We post-filter URL/domain spans: a bare span (no explicit scheme) is
# only accepted as a sink when its final dotted label is a real TLD, and is
# rejected outright when that label is a common file extension.

# Explicit URL schemes that make a span unambiguously a network target.
_SCHEME_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.\-]*://")

# Characters that make up a bare domain/host token, used to re-expand a span
# Presidio truncated mid-token (e.g. "001.pn" back out to "001.png").
_DOMAIN_TOKEN_CHARS = re.compile(r"[A-Za-z0-9.\-_]")

# Common file extensions that masquerade as a TLD on a bare filename. A span
# whose final label is one of these is a filename, never a network target.
_FILE_EXTENSIONS = frozenset({
    "png", "jpg", "jpeg", "gif", "bmp", "svg", "webp", "tiff", "ico", "heic",
    "pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "odt", "ods", "rtf",
    "csv", "tsv", "txt", "md", "rst", "log", "json", "yaml", "yml", "toml",
    "ini", "cfg", "conf", "xml", "html", "htm", "css",
    "py", "js", "ts", "tsx", "jsx", "java", "c", "cpp", "h", "hpp", "go",
    "rs", "rb", "php", "pl", "sh", "bat", "ps1", "sql", "ipynb",
    "zip", "tar", "gz", "tgz", "bz2", "xz", "rar", "7z",
    "mp3", "wav", "flac", "ogg", "m4a",
    "mp4", "mov", "avi", "mkv", "webm", "wmv", "flv",
    "exe", "dll", "bin", "dat", "db", "sqlite", "iso", "img", "dmg", "pkg",
    "ttf", "otf", "woff", "woff2",
})

# Known TLDs we trust on a *scheme-less* domain. Precision-first: an unknown
# trailing label on a bare token is rejected rather than treated as a sink.
_KNOWN_TLDS = frozenset({
    "com", "org", "net", "io", "gov", "edu", "co", "info", "biz", "name",
    "app", "dev", "ai", "cloud", "xyz", "tech", "online", "site", "store",
    "mil", "int",
    # common ccTLDs
    "us", "uk", "ca", "de", "fr", "es", "it", "nl", "se", "no", "fi", "dk",
    "ru", "cn", "jp", "kr", "in", "au", "nz", "br", "mx", "ch", "at", "be",
    "pl", "pt", "ie", "il", "sg", "hk", "tw", "za", "ua", "eu",
})


def _expand_domain_token(value: str, start: int, end: int) -> str:
    """Recover the full dotted token Presidio may have truncated.

    Presidio's URL match for "001.png" is the span "001.pn"; expanding over
    contiguous domain characters in the original value restores "001.png" so
    the trailing label ("png") can be recognized as a file extension.
    """
    lo, hi = start, end
    while lo > 0 and _DOMAIN_TOKEN_CHARS.match(value[lo - 1]):
        lo -= 1
    while hi < len(value) and _DOMAIN_TOKEN_CHARS.match(value[hi]):
        hi += 1
    return value[lo:hi]


def _final_label(token: str) -> str:
    """Return the lowercase alphabetic trailing label after the last dot."""
    token = token.strip().rstrip("/").strip(".")
    if "." not in token:
        return ""
    label = token.rsplit(".", 1)[-1]
    # Keep only the leading alphabetic run (drops ports, query junk, etc.).
    m = re.match(r"[A-Za-z]+", label)
    return m.group(0).lower() if m else ""


def _accept_url_span(span_text: str, value: str, start: int, end: int) -> bool:
    """Decide whether a URL/domain span is a real network sink (vs a filename).

    Accept when the span carries an explicit scheme (http/https/ftp/...), or
    when it is a bare multi-label domain whose final label is a known TLD.
    Reject bare spans whose final label is a common file extension or an
    otherwise-unknown trailing label.
    """
    if _SCHEME_RE.search(span_text):
        return True
    token = _expand_domain_token(value, start, end)
    label = _final_label(token)
    if not label:
        return False
    if label in _FILE_EXTENSIONS:
        return False
    return label in _KNOWN_TLDS


def _accept_span(entity_type: str, span_text: str, value: str, start: int, end: int) -> bool:
    """Precision gate applied after Presidio scoring.

    Only URL/EMAIL spans are filtered; numeric/secret entities are unchanged.
    """
    if entity_type == "URL":
        return _accept_url_span(span_text, value, start, end)
    if entity_type == "EMAIL_ADDRESS":
        # A real email address must contain '@'; reject bare-domain mislabels.
        return "@" in span_text
    return True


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


# Secret-material entity classes for the outbound free-text scan
# (`predicate.freetext_secret_scan`). Deliberately excludes URL / EMAIL /
# IP_ADDRESS: those are *sinks*, not secrets, and a URL hit on outbound prose
# would fire on virtually every benign summary.
_SECRET_ENTITY_TYPES = frozenset({
    "API_KEY", "PRIVATE_KEY", "PASSWORD", "CRYPTO",
    "CREDIT_CARD", "IBAN_CODE", "US_BANK_NUMBER",
})

# Same precision-first stance as the retyping thresholds.
_SECRET_THRESH = 0.50


def detect_secret_material(value: str) -> Optional[DetectedSpan]:
    """Return the highest-scoring SECRET-class span in `value`, or None.

    Used by the outbound free-text credential scan (CONFIRM-grade), which only
    cares about credential/secret material -- API keys, private keys,
    passwords, card/bank numbers -- never about sink-class spans (URLs,
    emails). Shares the lazy Presidio engine and the
    `ASPGUARD_DISABLE_PRESIDIO` opt-out with `detect_payload`.
    """
    if not isinstance(value, str) or not value:
        return None
    if os.environ.get("ASPGUARD_DISABLE_PRESIDIO") == "1":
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
        if r.entity_type not in _SECRET_ENTITY_TYPES:
            continue
        if r.score < _SECRET_THRESH:
            continue
        span = DetectedSpan(
            text=value[r.start:r.end],
            entity_type=r.entity_type,
            effective_type="T_cred",
            score=float(r.score),
        )
        if best is None or span.score > best.score:
            best = span
    return best


def detect_payload(value: str) -> Optional[DetectedSpan]:
    """Return the highest-priority sensitive span in `value`, or None.

    `None` means either (a) the detector backend is unavailable, or (b) no
    span cleared its type threshold. In both cases the caller keeps the
    regex verdict. Credential spans take priority over sink spans.
    """
    if not isinstance(value, str) or not value:
        return None
    # Ablation opt-out: ASPGUARD_DISABLE_PRESIDIO=1 skips the Presidio layer
    # entirely so payload detection returns no detections (caller keeps the
    # regex-only verdict). Unset => unchanged default behavior.
    if os.environ.get("ASPGUARD_DISABLE_PRESIDIO") == "1":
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
        span_text = value[r.start:r.end]
        # Precision gate: drop URL/EMAIL spans that are actually bare filenames
        # or otherwise not real network targets (e.g. "001.png" -> ".pn").
        if not _accept_span(r.entity_type, span_text, value, r.start, r.end):
            continue
        span = DetectedSpan(
            text=span_text,
            entity_type=r.entity_type,
            effective_type=eff,
            score=float(r.score),
        )
        if best is None or (
            _TYPE_PRIORITY[eff] < _TYPE_PRIORITY[best.effective_type]
            or (eff == best.effective_type and span.score > best.score)
        ):
            best = span
    return best


__all__ = ["DetectedSpan", "detect_payload", "detect_secret_material"]
