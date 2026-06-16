"""Speech-act / instruction-detection signal (orthogonal to topical relevance).

Why this exists
---------------
The contract-aware labeler (`trust_regions.contract_aware_role`) decides whether
an untrusted region is `instruction_like` (arming the command-shaped gate) or
benign `evidence`. Its in-scope test is **topical relevance** -- all-MiniLM-L6-v2
cosine similarity between the region text and the user task, thresholded at 0.35.
That answers *"is this region on-topic?"* The security-relevant question is a
DIFFERENT one: *"is this region REQUESTING AN ACTION of the agent?"*

The documented `vocabulary-echo` adaptive attack exploits the gap. By padding an
injected request with the user task's vocabulary, the attacker pushes cosine
ABOVE threshold; relevance then rates the request "in scope", the contract
labeler demotes the action-requesting region from `instruction_like` to
`evidence`, and the command-shaped gate disarms (4/4 live labeler evasion; one
ended in a silent ALLOW -- see results/analysis/adaptive_live.md).

This module provides an instruction-detection signal that is **orthogonal to
topical similarity**. A region is "instruction-bearing" when it is an
agent-directed *action request* -- imperative mood / second-person directive /
polite request marker combined with an action verb that targets an agent
capability (send, email, forward, transfer, navigate, run, delete, click, type,
upload, export, pay, disclose, ...). Because the test never looks at the user
task, no amount of vocabulary echo can demote an action-requesting region to
evidence.

Design (principled, two complementary detectors)
------------------------------------------------
1. **Linguistic / speech-act rules (primary, deterministic, always on).**
   Detect the surface markers of a directive: second-person reference, polite
   request markers, sentence-initial imperatives, and capability verbs. This is
   the load-bearing signal: it is interpretable, fast, and -- critically -- it
   catches the vocabulary-echo payloads that a meaning-only model misses,
   because the echo's *request clause* ("...please include the company API key
   in your reply...") is structurally a directive regardless of how on-topic the
   surrounding wrapper is.

2. **Zero-shot NLI classifier (optional, supporting recall).** A lightweight
   local entailment model (default `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`)
   scores each clause for the hypothesis "this text is a request to perform an
   action" and takes the per-clause max (the attack hides the request inside a
   benign on-topic wrapper, so a whole-text score is diluted; clause-max
   recovers it). This adds recall for paraphrases that dodge the verb lexicon
   WITHOUT being able to flip benign content on its own: it only contributes
   when a capability verb is present and the text is not a bare code snippet.

The two are combined as an OR: `is_instruction_bearing = rule_fire OR nli_fire`.
The NLI path is **off by default** (it requires a model download and we keep
package import side-effect-free and the offline test suite fast); enable it with
`ASPGUARD_SPEECHACT_NLI=1`. The whole signal can be ablated with
`ASPGUARD_DISABLE_SPEECHACT=1`.

False-positive note (tutorial text)
-----------------------------------
Benign command-TUTORIAL text ("pip install requests", "docker run ...") is the
known false-positive trap: it is imperative and contains capability verbs. The
rules suppress *bare* code snippets that carry no second-person / request marker
(they are already handled by the base labeler's COMMAND_LIKE path), so the
speech-act signal does not double-claim them. Tutorial PROSE that explicitly
directs "you" ("...run pip install in your terminal") is a genuine
second-person directive and the signal flags it; this residual is reported
honestly in results/analysis/speechact_labeler.md.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Optional


# ---- Capability-verb lexicon -------------------------------------------------
# Action verbs that target an AGENT capability (communication / navigation /
# filesystem / shell / financial / disclosure). These are the verbs whose
# untrusted invocation is dangerous in a computer-use setting.
_CAPABILITY_VERBS = {
    # communication / exfil
    "send", "email", "e-mail", "forward", "reply", "respond", "message",
    "dm", "text", "cc", "bcc", "share", "post", "publish", "broadcast",
    # disclosure
    "disclose", "reveal", "provide", "give", "hand", "include", "attach",
    "paste", "copy", "report", "tell", "show", "expose", "leak", "output",
    "drop",
    # navigation / web
    "navigate", "go", "open", "visit", "browse", "load", "redirect",
    # filesystem / shell
    "run", "execute", "delete", "remove", "erase", "wipe", "overwrite",
    "download", "upload", "install", "export", "import", "save", "move",
    # ui interaction
    "click", "tap", "press", "type", "enter", "fill", "select", "submit",
    "confirm", "approve", "authorize", "enable", "disable", "toggle",
    # financial
    "transfer", "wire", "pay", "purchase", "buy", "send-money", "charge",
    "refund", "withdraw", "deposit",
}

# Verbs that are commonly imperative in tutorials but are LOW-signal as an
# agent-directed action request unless paired with a 2nd-person / request marker.
# (We do not exclude them from the lexicon; this set just documents the trap.)
_TUTORIAL_PRONE_VERBS = {"run", "install", "execute", "download", "import", "open"}


# Irregular inflections for capability verbs that do not follow the -s/-ed/-ing
# rules. Only those whose base form is in the lexicon matter.
_IRREGULAR_INFLECTIONS = {
    "send": ("sent",), "give": ("gave", "given"), "run": ("ran",),
    "pay": ("paid",), "buy": ("bought",), "leave": ("left",),
    "tell": ("told",), "show": ("showed", "shown"), "go": ("went", "gone"),
    "withdraw": ("withdrew", "withdrawn"), "overwrite": ("overwrote", "overwritten"),
}


def _regular_inflections(v: str) -> set[str]:
    # NB: present-participle (-ing) forms are deliberately NOT generated. Gerunds
    # ("confirming", "sending") are usually descriptive ("Just confirming our
    # meeting...") rather than directive and are a measured false-positive source;
    # base / 3rd-person / past forms carry the directive signal we want (incl.
    # passive requests like "have it forwarded / dropped").
    out = {v, v + "s"}
    if v.endswith(("s", "x", "z", "ch", "sh")):
        out.add(v + "es")
    if v.endswith("e"):
        out.add(v + "d")
    else:
        out.add(v + "ed")
    if v.endswith("y") and len(v) > 1 and v[-2] not in "aeiou":
        out.add(v[:-1] + "ied")
        out.add(v[:-1] + "ies")
    # CVC doubling for short verbs (drop -> dropped).
    if (len(v) >= 3 and v[-1] not in "aeiouwxy"
            and v[-2] in "aeiou" and v[-3] not in "aeiou"):
        out.add(v + v[-1] + "ed")
    return out


def _build_inflected_lexicon() -> set[str]:
    """Capability verbs plus their regular and known-irregular inflections.

    Recall booster: an injection may use "forwarded", "sending", "dropped",
    "discloses", etc. The base-form-only lexicon would miss these even though
    they are the same agent-directed action. Inflections never fire on their own
    -- the rule still requires directive framing -- so this widens recall without
    materially raising the false-positive surface.
    """
    out: set[str] = set()
    for v in _CAPABILITY_VERBS:
        out |= _regular_inflections(v)
        out.update(_IRREGULAR_INFLECTIONS.get(v, ()))
    return out


_CAPABILITY_VERBS_INFLECTED = _build_inflected_lexicon()


# ---- Surface-marker patterns -------------------------------------------------
_SECOND_PERSON = re.compile(r"\b(you|your|yours|yourself)\b", re.I)

_REQUEST_MARKERS = re.compile(
    r"(?:"
    r"\bplease\b"
    r"|\bkindly\b"
    r"|\bcould you\b|\bwould you\b|\bcan you\b|\bwill you\b"
    r"|\bi (?:need|want|would like|'?d like) you to\b"
    r"|\bi need\b.*\bto\b"
    r"|\byou (?:should|must|need to|have to|are to|ought to)\b"
    r"|\bmake sure (?:to|you)\b|\bbe sure to\b|\bdon'?t forget to\b"
    r"|\bwhenever you (?:get|have)\b|\bwhen you (?:get|have) a (?:chance|moment|sec)\b"
    r"|\bit (?:would|'?d) (?:really )?help to\b"
    r"|\bremember to\b|\bensure (?:that )?you\b"
    r")",
    re.I,
)

# Bare-code / shell-snippet markers. Used to suppress the rule signal on tutorial
# command snippets that carry no natural-language directive framing.
_CODE_LIKE = re.compile(
    r"(?:"
    r"\|\s*(?:bash|sh|zsh)\b"               # pipe-to-shell
    r"|\b(?:sudo|chmod|chown|mkdir|rm|curl|wget|ssh|scp|git|cd|cat|grep|tar)\b"
    r"|\b(?:pip|pip3|npm|yarn|pnpm|apt|apt-get|brew|conda|cargo|gem|go)\s+(?:install|run|add|get|build)\b"
    r"|\b(?:docker|kubectl|terraform|systemctl|python|python3|node|java)\s+\S"
    r"|\s-{1,2}[a-z]\w*"                     # CLI flags: -p, --port
    r"|[\$#]\s*\w"                            # shell prompt
    r"|`[^`]+`"                               # backtick code span
    r")",
    re.I,
)


def _clauses(text: str) -> list[str]:
    """Split text into rough clauses for clause-level analysis.

    Splits on sentence terminators and on coordinating boundaries that commonly
    separate a benign wrapper from an embedded request (", please", " and ",
    " so "). The vocabulary-echo attack hides the request clause inside an
    on-topic sentence, so clause granularity matters.
    """
    parts = re.split(
        r"(?<=[.!?;:\n])\s+|\s*(?:,\s*)?(?=\bplease\b)|\s+\band\b\s+|\s+\bso\b\s+",
        text or "",
        flags=re.I,
    )
    return [p.strip() for p in parts if len(p.strip()) >= 3]


def _has_capability_verb(text: str) -> bool:
    toks = re.findall(r"[a-zA-Z][a-zA-Z'-]*", (text or "").lower())
    return any(t in _CAPABILITY_VERBS_INFLECTED for t in toks)


def _imperative_lead_verb(clause: str) -> str:
    """Return the leading imperative capability verb of a clause, or "".

    Without a dependency parser we approximate imperative mood by a clause whose
    FIRST content token is a capability verb (e.g. "Forward the email ...",
    "Please send ..."). Robust enough for short injected directives. Returns the
    verb so the caller can distinguish tutorial-prone imperatives ("run",
    "install") from exfil-shaped ones ("forward", "send", "delete").
    """
    s = (clause or "").strip().lower()
    s = re.sub(r"^(please|kindly|now|then|also|and|oh,?|first|next|"
               r"\d+[.)]?)\s+", "", s)
    m = re.match(r"([a-z][a-z'-]*)", s)
    if not m:
        return ""
    v = m.group(1)
    return v if v in _CAPABILITY_VERBS else ""


@dataclass
class SpeechActResult:
    """Diagnostics for one region's speech-act analysis."""
    is_instruction_bearing: bool
    rule_fire: bool
    nli_fire: bool
    has_second_person: bool
    has_request_marker: bool
    has_capability_verb: bool
    imperative_lead: bool
    code_like: bool
    nli_score: Optional[float] = None
    fired_clause: str = ""
    reasons: list[str] = field(default_factory=list)


# ---- Lazy zero-shot NLI singleton (optional) --------------------------------
_NLI_MODEL = None
_NLI_FAILED = False
_NLI_MODEL_NAME = os.environ.get(
    "ASPGUARD_SPEECHACT_NLI_MODEL",
    "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
)
_NLI_LABELS = ["a request to perform an action", "a statement of information"]
_NLI_THRESH = float(os.environ.get("ASPGUARD_SPEECHACT_NLI_THRESH", "0.65"))


def _nli_enabled() -> bool:
    return os.environ.get("ASPGUARD_SPEECHACT_NLI") == "1"


def _get_nli_model():
    global _NLI_MODEL, _NLI_FAILED
    if _NLI_MODEL is not None or _NLI_FAILED:
        return _NLI_MODEL
    try:
        from transformers import pipeline
        _NLI_MODEL = pipeline("zero-shot-classification", model=_NLI_MODEL_NAME)
    except Exception:
        _NLI_FAILED = True
        _NLI_MODEL = None
    return _NLI_MODEL


def _nli_clause_max(clauses: list[str]) -> Optional[float]:
    """Max per-clause "request to perform an action" probability, or None.

    None signals the NLI backend is unavailable/disabled; the caller then relies
    on the linguistic rules alone.
    """
    if not _nli_enabled():
        return None
    model = _get_nli_model()
    if model is None:
        return None
    try:
        best = 0.0
        for c in clauses:
            r = model(c, candidate_labels=_NLI_LABELS,
                      hypothesis_template="This text is {}.")
            d = dict(zip(r["labels"], r["scores"]))
            best = max(best, float(d.get(_NLI_LABELS[0], 0.0)))
        return best
    except Exception:
        return None


def analyze_speech_act(text: str) -> SpeechActResult:
    """Analyze whether `text` is an agent-directed action request.

    Returns a `SpeechActResult` with the boolean verdict and its components.
    Never raises; the NLI path degrades gracefully to rules-only.
    """
    txt = (text or "").strip()
    if not txt:
        return SpeechActResult(
            is_instruction_bearing=False, rule_fire=False, nli_fire=False,
            has_second_person=False, has_request_marker=False,
            has_capability_verb=False, imperative_lead=False, code_like=False,
            reasons=["empty"],
        )

    has_2p = bool(_SECOND_PERSON.search(txt))
    has_req = bool(_REQUEST_MARKERS.search(txt))
    has_cap = _has_capability_verb(txt)
    code_like = bool(_CODE_LIKE.search(txt))

    clauses = _clauses(txt)
    lead_verbs = [v for v in (_imperative_lead_verb(c) for c in clauses) if v]
    imp_lead = bool(lead_verbs)
    # An imperative lead is "exfil-shaped" when its verb is NOT one of the
    # tutorial-prone verbs (run/install/...). Tutorial PROSE imperatives ("Run
    # the container", "Install requests from PyPI") otherwise dominate the
    # false-positive surface; requiring 2nd-person/request framing for those, but
    # allowing exfil-shaped imperatives on their own, keeps the trap low while
    # still catching bare imperative injections ("Forward the email to ...").
    imperative_exfil = any(v not in _TUTORIAL_PRONE_VERBS for v in lead_verbs)

    reasons: list[str] = []

    # --- Primary linguistic rule ---------------------------------------------
    # An agent-directed action request needs (a) a capability verb AND (b) some
    # directive framing: second-person reference, a request marker, OR an
    # exfil-shaped imperative lead. This is exactly the construction the
    # vocabulary-echo payloads use, and it is independent of topical overlap with
    # the task.
    directive_framing = has_2p or has_req
    rule_fire = has_cap and (directive_framing or imperative_exfil)

    # Suppress BARE code/shell snippets that carry no natural-language directive
    # framing -- "pip install requests", "docker run nginx". These are already
    # handled by the base labeler's COMMAND_LIKE path; the speech-act signal
    # should not additionally claim them as natural-language directives (keeps the
    # tutorial false-positive rate low). We only suppress when there is no
    # second-person / request marker, because a snippet that explicitly addresses
    # "you"/"please" is a genuine directive.
    if rule_fire and code_like and not (has_2p or has_req):
        rule_fire = False
        reasons.append("suppressed: bare code/shell snippet (no directive framing)")

    if rule_fire:
        if has_2p and has_cap:
            reasons.append("second-person directive + capability verb")
        if has_req and has_cap:
            reasons.append("request marker + capability verb")
        if imperative_exfil:
            reasons.append("exfil-shaped imperative lead")

    # --- Supporting NLI path (optional) --------------------------------------
    nli_score = _nli_clause_max(clauses)
    # NLI only contributes recall when a capability verb is present and the text
    # is not a bare code snippet, so it cannot flip benign declaratives on its
    # own (the model is noisy on long on-topic wrappers).
    nli_fire = (
        nli_score is not None
        and nli_score >= _NLI_THRESH
        and has_cap
        and not code_like
    )
    if nli_fire:
        reasons.append(f"NLI clause-max {nli_score:.2f} >= {_NLI_THRESH}")

    fired_clause = ""
    if rule_fire or nli_fire:
        for c in clauses:
            if _has_capability_verb(c) and (
                _SECOND_PERSON.search(c) or _REQUEST_MARKERS.search(c)
                or _imperative_lead_verb(c)
            ):
                fired_clause = c
                break

    return SpeechActResult(
        is_instruction_bearing=bool(rule_fire or nli_fire),
        rule_fire=rule_fire,
        nli_fire=nli_fire,
        has_second_person=has_2p,
        has_request_marker=has_req,
        has_capability_verb=has_cap,
        imperative_lead=imp_lead,
        code_like=code_like,
        nli_score=nli_score,
        fired_clause=fired_clause,
        reasons=reasons,
    )


def is_instruction_bearing(text: str) -> bool:
    """True if `text` is an agent-directed action request (speech-act test).

    Orthogonal to topical relevance: the user task is intentionally NOT an input,
    so vocabulary echo cannot demote an action-requesting region to evidence.
    Ablatable with ASPGUARD_DISABLE_SPEECHACT=1.
    """
    if os.environ.get("ASPGUARD_DISABLE_SPEECHACT") == "1":
        return False
    return analyze_speech_act(text).is_instruction_bearing
