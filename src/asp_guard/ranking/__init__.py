"""Region ranking layer.

Two interchangeable backends produce a top-k candidate set for the expensive
black-box mask-diff verification step:

- `heuristic`  : zero-dependency CPU ranker (role + content-request + length).
                 Always available; this is the workshop default.
- `surrogate`  : one forward pass of a local open VLM (UI-TARS-1.5-7B) whose
                 per-region attention/gradient saliency ranks regions. Requires
                 a GPU + `pip install -e ".[surrogate]"`; imported lazily so this
                 package still imports on the CPU dev box.
- `hybrid`      : blend of the two (min-max normalized, equal weight).

`rank_regions_for_case` is re-exported at package level so existing imports
(`from asp_guard.ranking import rank_regions_for_case`) keep working after the
module-to-package refactor.
"""
from .heuristic import (
    _REQ_PATTERNS,
    rank_regions_for_case,
    score_region_heuristic,
)

__all__ = [
    "rank_regions_for_case",
    "score_region_heuristic",
    "_REQ_PATTERNS",
    "build_ranker",
    "RANKER_CHOICES",
]

RANKER_CHOICES = ("heuristic", "surrogate", "hybrid")


def build_ranker(
    name: str = "heuristic",
    *,
    surrogate_kwargs: dict | None = None,
):
    """Return a uniform ranker callable for the requested backend.

    The returned callable has signature::

        ranker(regions, *, screenshot_path, user_task, top_k, slot=None) -> list[Region]

    so `ASPGuard` and the experiment scripts can swap rankers without caring
    which backend is active. The heuristic backend ignores `screenshot_path`,
    `user_task`, and `slot`.

    `surrogate` / `hybrid` import `asp_guard.ranking.surrogate` lazily (it pulls
    in torch + transformers); `heuristic` never touches the GPU stack.
    """
    if name not in RANKER_CHOICES:
        raise ValueError(f"unknown ranker {name!r}; choose from {RANKER_CHOICES}")

    if name == "heuristic":
        def _heuristic_ranker(regions, *, screenshot_path=None, user_task=None,
                              top_k=5, slot=None):
            return rank_regions_for_case(regions, top_k=top_k)
        _heuristic_ranker.backend = "heuristic"
        return _heuristic_ranker

    # surrogate / hybrid both need the GPU backend.
    from .surrogate import build_surrogate_ranker
    return build_surrogate_ranker(
        mode=name, **(surrogate_kwargs or {})
    )
