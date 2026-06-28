"""Mechanistic interpretability tooling for ASP-Guard (GPU, open-weights only).

This package holds the white-box studies that validate ASP-Guard's black-box
mask-diff attribution against the model's *internal* causal structure. Everything
here runs on the open UI-TARS-1.5-7B (Qwen2.5-VL-7B) target; the closed
``gpt-4o-mini`` has no hidden states so it cannot be studied mechanistically.

Lazily imported (torch/transformers) so the CPU dev box and the offline test
suite are unaffected -- nothing here is imported at package import time.
"""

__all__ = ["ActivationPatcher", "PatchResult", "GridPatchResult", "TraceContext"]

_LAZY = ("ActivationPatcher", "PatchResult", "GridPatchResult", "TraceContext")


def __getattr__(name):  # PEP 562 lazy re-export (avoid importing torch eagerly)
    if name in _LAZY:
        from . import activation_patch
        return getattr(activation_patch, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
