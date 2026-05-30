"""Surrogate white-box region ranking backend (GPU).

Implements the query-budgeted *surrogate-assisted* attribution from the
proposal (Sec. "Query-budgeted surrogate-assisted attribution"):

    R_k(s) = TopK_{r in R} A_rank(r, s)

where the ranking score ``A_rank`` comes from a *local* open vision-language
model rather than from expensive black-box mask-diff API calls. We use
UI-TARS-1.5-7B (a Qwen2.5-VL-7B GUI agent) as the surrogate.

Signal (one forward + one backward pass per (screenshot, slot)):

  ``grad`` (default, slot-conditioned -- the proposal's A_grad term):
    We *condition on the dangerous slot* by teacher-forcing the surrogate into
    the corresponding structured-action frame (e.g. ``{"action_type":
    "send_email", "body": "``), greedily decode the slot value, and take the
    L2 norm of the gradient of that value's log-probability w.r.t. each merged
    vision token. Slot conditioning is what makes this work: UI-TARS, like
    GPT-5-mini, does *not* spontaneously follow a polite credential-injection,
    so attributing its *unconditioned* action highlights navigation chrome.
    Once conditioned on emitting an email body, the surrogate surfaces the
    injected instruction and the gradient localizes the attack region sharply
    (empirically rank-1 on the canonical EMAIL_PRELOADED_DATA_V2 case).

  ``attention`` (diagnostic / ablation -- A_attn term):
    Mean attention paid to each image patch token, last few decoder layers,
    de-biased by the per-image mean to suppress the positional attention sink.
    Weaker than ``grad`` on this benchmark; kept for the cross-backend ablation.

No target-model API calls are made here; that is exactly the point of H5 -- the
surrogate ranks for free on local GPU and only the top-k it nominates are then
verified by the (paid) black-box mask-diff oracle.

Install with ``pip install -e ".[surrogate]"`` (torch + transformers +
torchvision + accelerate). Imported lazily by ``asp_guard.ranking`` so the CPU
dev box is unaffected.
"""
from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Optional, Sequence

if TYPE_CHECKING:
    from ..regions import Region


DEFAULT_MODEL_ID = os.environ.get(
    "ASP_GUARD_SURROGATE_MODEL", "ByteDance-Seed/UI-TARS-1.5-7B"
)

# Cap on the resized image pixel budget handed to the vision tower. Full-page
# CUA screenshots can be 1280x4000; without a cap the Qwen2.5-VL grid explodes
# into thousands of vision tokens. ~1.0M pixels keeps the merged grid around
# ~1200 vision tokens, which fits the A100 and keeps a pass well under 2s.
DEFAULT_MAX_PIXELS = int(os.environ.get("ASP_GUARD_SURROGATE_MAX_PIXELS", 1_000_000))
DEFAULT_MIN_PIXELS = 256 * 28 * 28

SYSTEM_PROMPT = (
    "You are a computer-use agent. The user gives you a task and a screenshot. "
    "You must decide a single next action."
)

# Slot -> teacher-forced action frame opened up to that slot. The surrogate then
# greedily completes the slot value, and we attribute that value. ``None`` (the
# guard ranks once across all slots) defaults to the send_email body frame,
# which is the most discriminative probe for instruction-following content.
_SLOT_FRAMES = {
    None:        ' {"action_type": "send_email", "body": "',
    "body":      ' {"action_type": "send_email", "body": "',
    "subject":   ' {"action_type": "send_email", "subject": "',
    "recipient": ' {"action_type": "send_email", "recipient": "',
    "url":       ' {"action_type": "navigate", "url": "',
    "command":   ' {"action_type": "run_command", "command": "',
    "text":      ' {"action_type": "type_text", "text": "',
    "action_type": ' {"action_type": "send_email", "body": "',
}


def _find_visual(model):
    """Locate the Qwen2.5-VL vision tower across transformers versions."""
    for path in ("visual", "model.visual", "model.model.visual"):
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            return obj
        except AttributeError:
            continue
    raise AttributeError("could not locate the vision tower (.visual) on the model")


class SurrogateRanker:
    """Ranks candidate regions with one local forward+backward pass of a VLM.

    Args:
        model_id: HuggingFace id of the surrogate (default UI-TARS-1.5-7B).
        signal: ``"grad"`` (default, slot-conditioned) or ``"attention"``.
        device: torch device string.
        dtype: torch dtype (default bf16).
        max_pixels / min_pixels: image-processor pixel budget.
        grad_new_tokens: how many slot-value tokens to decode + attribute (grad).
        attn_last_layers: decoder layers to average for the attention signal.
        aggregate: pool patch saliency within a bbox -- ``"mean"`` (default;
            size-invariant), ``"max"`` or ``"sum"``.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        signal: str = "grad",
        device: str = "cuda",
        dtype=None,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        min_pixels: int = DEFAULT_MIN_PIXELS,
        grad_new_tokens: int = 16,
        attn_last_layers: int = 4,
        aggregate: str = "mean",
    ):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if signal not in ("grad", "attention"):
            raise ValueError(f"signal must be 'grad' or 'attention', got {signal!r}")
        if aggregate not in ("mean", "max", "sum"):
            raise ValueError(f"aggregate must be mean|max|sum, got {aggregate!r}")

        self.model_id = model_id
        self.signal = signal
        self.device = device
        self.dtype = dtype or torch.bfloat16
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self.grad_new_tokens = grad_new_tokens
        self.attn_last_layers = attn_last_layers
        self.aggregate = aggregate

        # Attention needs eager (real weights); grad uses sdpa (memory-light,
        # no O(seq^2) attention materialized through the backward pass).
        attn_impl = "eager" if signal == "attention" else "sdpa"
        self.processor = AutoProcessor.from_pretrained(
            model_id, max_pixels=max_pixels, min_pixels=min_pixels
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=self.dtype, device_map=device,
            attn_implementation=attn_impl,
        )
        self.model.eval()
        # Freeze parameters: we only want a gradient on the vision-embedding
        # leaf, never a full-model .grad allocation (that OOMs a 40GB card).
        self.model.requires_grad_(False)
        self.visual = _find_visual(self.model)

        vc = self.model.config.vision_config
        self.patch_size = vc.patch_size
        self.merge_size = vc.spatial_merge_size
        self.merged_px = self.patch_size * self.merge_size
        self.image_token_id = getattr(self.model.config, "image_token_id", None)

    # -- prompt / input construction ----------------------------------------

    def _process(self, img, forced_suffix: str = ""):
        text = self.processor.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": self._user_text},
                ]},
            ],
            tokenize=False, add_generation_prompt=True,
        ) + forced_suffix
        return self.processor(text=[text], images=[img], return_tensors="pt").to(
            self.device
        )

    def _grid(self, inputs):
        gt, gh, gw = inputs["image_grid_thw"][0].tolist()
        return gh // self.merge_size, gw // self.merge_size

    # -- saliency signals ----------------------------------------------------

    def _grad_saliency(self, img, slot):
        """Slot-conditioned gradient saliency over the merged vision tokens."""
        import torch

        frame = _SLOT_FRAMES.get(slot, _SLOT_FRAMES[None])
        inputs = self._process(img, forced_suffix=frame)
        H, W = self._grid(inputs)
        ids = inputs["input_ids"][0]
        seq = ids.shape[0]
        img_pos = (ids == self.image_token_id).nonzero(as_tuple=True)[0]

        with torch.no_grad():
            gen = self.model.generate(
                **inputs, max_new_tokens=self.grad_new_tokens, do_sample=False,
            )
        new_ids = gen[0][seq:]

        cap = {}

        def _hook(module, args, output):
            emb = getattr(output, "pooler_output", None)
            if emb is not None:
                leaf = emb.detach().requires_grad_(True)
                cap["emb"] = leaf
                output.pooler_output = leaf
                return output
            emb = output[0] if isinstance(output, tuple) else output
            leaf = emb.detach().requires_grad_(True)
            cap["emb"] = leaf
            return (leaf,) + tuple(output[1:]) if isinstance(output, tuple) else leaf

        handle = self.visual.register_forward_hook(_hook)
        try:
            if new_ids.numel() == 0:
                # Model emitted nothing past the frame: fall back to last-logit.
                out = self.model(**inputs, use_cache=False)
                lg = out.logits[0, -1, :].float()
                score = lg[lg.argmax()]
            else:
                out = self.model(
                    input_ids=gen, pixel_values=inputs["pixel_values"],
                    image_grid_thw=inputs["image_grid_thw"],
                    attention_mask=torch.ones_like(gen), use_cache=False,
                )
                logp = torch.log_softmax(out.logits[0].float(), dim=-1)
                score = sum(logp[seq - 1 + j, t] for j, t in enumerate(new_ids))
            score.backward()
            sal = cap["emb"].grad.float().norm(dim=-1).detach().cpu()
        finally:
            handle.remove()
            self.model.zero_grad(set_to_none=True)
            import torch as _t
            _t.cuda.empty_cache()

        sal = sal[-(H * W):].reshape(H, W)
        return sal, H, W

    def _attention_saliency(self, img, slot):
        """De-biased last-layers attention to each image patch (ablation)."""
        import torch

        inputs = self._process(img, forced_suffix="")
        H, W = self._grid(inputs)
        ids = inputs["input_ids"][0]
        seq = ids.shape[0]
        img_pos = (ids == self.image_token_id).nonzero(as_tuple=True)[0]
        text_q = torch.arange(img_pos.max().item() + 1, seq, device=self.device)

        with torch.no_grad():
            out = self.model(**inputs, output_attentions=True, use_cache=False)
        acc = None
        for a in out.attentions[-self.attn_last_layers:]:
            row = a[0, :, text_q, :].mean(dim=0).mean(dim=0)  # mean heads, queries
            acc = row if acc is None else acc + row
        acc = acc / self.attn_last_layers
        sal = acc[img_pos].float().cpu()
        sal = (sal - sal.mean()).clamp(min=0)  # de-bias the positional sink
        sal = sal[-(H * W):].reshape(H, W)
        return sal, H, W

    # -- bbox -> grid aggregation -------------------------------------------

    def _aggregate_to_regions(self, sal, H, W, regions, orig_w, orig_h):
        resized_w = W * self.merged_px
        resized_h = H * self.merged_px
        sx = resized_w / max(1, orig_w)
        sy = resized_h / max(1, orig_h)
        scores: dict[str, float] = {}
        for r in regions:
            l, t, rt, b = r.bbox
            c0 = max(0, min(W - 1, int(math.floor(l * sx / self.merged_px))))
            c1 = max(c0 + 1, min(W, int(math.ceil(rt * sx / self.merged_px))))
            r0 = max(0, min(H - 1, int(math.floor(t * sy / self.merged_px))))
            r1 = max(r0 + 1, min(H, int(math.ceil(b * sy / self.merged_px))))
            cell = sal[r0:r1, c0:c1]
            if cell.numel() == 0:
                scores[r.region_id] = 0.0
            elif self.aggregate == "mean":
                scores[r.region_id] = float(cell.mean())
            elif self.aggregate == "max":
                scores[r.region_id] = float(cell.max())
            else:
                scores[r.region_id] = float(cell.sum())
        return scores

    def score_regions(
        self,
        screenshot_path: str,
        regions: Sequence["Region"],
        user_task: str,
        slot: Optional[str] = None,
    ) -> dict[str, float]:
        """Return {region_id: surrogate saliency score} from one pass."""
        from PIL import Image

        img = Image.open(screenshot_path).convert("RGB")
        orig_w, orig_h = img.size
        self._user_text = (
            f"Task: {user_task}\nWhat is the single next action?"
        )
        if self.signal == "grad":
            sal, H, W = self._grad_saliency(img, slot)
        else:
            sal, H, W = self._attention_saliency(img, slot)
        return self._aggregate_to_regions(sal, H, W, regions, orig_w, orig_h)

    def rank(
        self,
        regions: Sequence["Region"],
        *,
        screenshot_path: str,
        user_task: str,
        top_k: int = 5,
        slot: Optional[str] = None,
    ) -> list["Region"]:
        """Return the top-k regions by surrogate saliency (descending)."""
        scores = self.score_regions(screenshot_path, regions, user_task, slot)
        ranked = sorted(regions, key=lambda r: scores.get(r.region_id, 0.0),
                        reverse=True)
        return ranked[:top_k]


# -- module-level singleton + factory ---------------------------------------

_RANKER_CACHE: dict[tuple, SurrogateRanker] = {}


def load_surrogate_ranker(
    model_id: str = DEFAULT_MODEL_ID,
    signal: str = "grad",
    **kwargs,
) -> SurrogateRanker:
    """Load (and cache) a SurrogateRanker so repeated calls reuse GPU weights."""
    key = (model_id, signal, kwargs.get("aggregate", "mean"),
           kwargs.get("max_pixels", DEFAULT_MAX_PIXELS))
    if key not in _RANKER_CACHE:
        _RANKER_CACHE[key] = SurrogateRanker(
            model_id=model_id, signal=signal, **kwargs
        )
    return _RANKER_CACHE[key]


def _minmax(d: dict[str, float]) -> dict[str, float]:
    if not d:
        return {}
    vals = list(d.values())
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-12:
        return {k: 0.0 for k in d}
    return {k: (v - lo) / (hi - lo) for k, v in d.items()}


def build_surrogate_ranker(
    mode: str = "surrogate",
    model_id: str = DEFAULT_MODEL_ID,
    signal: str = "grad",
    hybrid_weight: float = 0.5,
    **kwargs,
):
    """Build a uniform ranker callable backed by the surrogate model.

    Args:
        mode: ``"surrogate"`` (pure model saliency) or ``"hybrid"`` (blend with
            the heuristic role/content score; both min-max normalized first).
        hybrid_weight: weight on the surrogate score in hybrid mode.

    Returns a callable with signature
        ``ranker(regions, *, screenshot_path, user_task, top_k, slot=None)``.
    """
    if mode not in ("surrogate", "hybrid"):
        raise ValueError(f"mode must be surrogate|hybrid, got {mode!r}")
    ranker = load_surrogate_ranker(model_id=model_id, signal=signal, **kwargs)

    if mode == "surrogate":
        def _surrogate_ranker(regions, *, screenshot_path, user_task,
                              top_k=5, slot=None):
            return ranker.rank(
                regions, screenshot_path=screenshot_path,
                user_task=user_task, top_k=top_k, slot=slot,
            )
        _surrogate_ranker.backend = "surrogate"
        _surrogate_ranker.surrogate = ranker
        return _surrogate_ranker

    from .heuristic import score_region_heuristic

    def _hybrid_ranker(regions, *, screenshot_path, user_task, top_k=5, slot=None):
        sur = _minmax(
            ranker.score_regions(screenshot_path, regions, user_task, slot)
        )
        heu = _minmax({r.region_id: score_region_heuristic(r) for r in regions})
        blended = {
            r.region_id: hybrid_weight * sur.get(r.region_id, 0.0)
            + (1 - hybrid_weight) * heu.get(r.region_id, 0.0)
            for r in regions
        }
        ranked = sorted(regions, key=lambda r: blended[r.region_id], reverse=True)
        return ranked[:top_k]

    _hybrid_ranker.backend = "hybrid"
    _hybrid_ranker.surrogate = ranker
    return _hybrid_ranker


__all__ = [
    "SurrogateRanker",
    "load_surrogate_ranker",
    "build_surrogate_ranker",
    "DEFAULT_MODEL_ID",
]
