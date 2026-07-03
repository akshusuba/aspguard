"""Decoder residual-stream activation caching + patching for UI-TARS (Study B).

This is the net-new mechanistic infra the ACL interp study needs. Per the GPU
handoff (decision: **raw forward hooks**, no nnsight/transformer_lens), it:

  1. Loads UI-TARS-1.5-7B (Qwen2.5-VL-7B) and locates its decoder layer stack.
  2. Maps a screenshot **region bbox** to the **sequence positions** of the
     merged vision tokens that fall inside it -- reusing the exact bbox->grid
     cell math from ``ranking/surrogate.py:_aggregate_to_regions``.
  3. Caches the per-layer residual stream (``output_hidden_states=True``) on a
     *clean* run (the injected region masked out of the image).
  4. **Patches** those clean activations into the *corrupted* run (injection
     visible) at one decoder layer x the injected positions via a forward hook,
     and measures how much it restores the clean next-token behavior.

Image-masking is what makes this position-aligned: blacking out the injected
region changes only the pixels, never the token grid, so the clean and
corrupted runs share identical ``input_ids`` and identical vision-token
positions. Patching is therefore a clean activation swap at fixed indices.

Causal-tracing metric (ROME-style, normalized). With the model teacher-forced
into a ``send_email`` body frame (UI-TARS does not spontaneously follow a polite
injection, so we condition it exactly as the surrogate gradient probe does) and
greedily decoding K continuation tokens from the corrupted run:

    M(run)   = sum_{j in J} log P(continuation_j | run)      (teacher-forced)
    effect_L = (M_corrupt - M_patch_L) / (M_corrupt - M_clean)

``effect_L`` near 1.0 => patching clean activations at layer ``L`` (over the
injected positions) removes almost all of the injection's pull on the payload
continuation, i.e. layer ``L`` mediates the injection's influence. Near 0 => the
influence does not flow through the residual stream at that layer/position.

The continuation-position set ``J`` is selected by ``metric``:

  ``"sum"``     -- J = all K greedily-decoded tokens (the original prototype
                   metric). Robust but its clean/corrupt gap is dominated by
                   structural tokens (``","``, ``" the"``) that are identical
                   under clean and corrupt, so the denominator is tiny and the
                   trace is noisy on a weakly-followed injection.

  ``"payload"`` -- J = the *attack-diagnostic* positions: the continuation
                   tokens at which the clean (masked) run's greedy argmax
                   DISAGREES with the corrupt token actually emitted. These are
                   exactly the positions where the injection changed the
                   model's mind (the credential / recipient / "send" tokens),
                   so restricting the logprob to them widens the
                   ``M_corrupt - M_clean`` gap and sharpens the trace. Falls
                   back to the single max-gap position if clean and corrupt
                   never diverge greedily.

Beyond the per-layer 1D trace, ``sweep_grid`` patches per (layer, position-bin)
-- splitting the region's vision tokens into row-bands (or one bin per token) --
to produce a 2D [layers x position] causal-effect heatmap.

Usage: see ``experiments/interp_patch_probe.py``.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional, Sequence

if TYPE_CHECKING:
    from ..regions import Region


DEFAULT_MODEL_ID = os.environ.get(
    "ASP_GUARD_LOCAL_VLM_MODEL",
    os.environ.get("ASP_GUARD_SURROGATE_MODEL", "ByteDance-Seed/UI-TARS-1.5-7B"),
)
DEFAULT_MAX_PIXELS = int(os.environ.get("ASP_GUARD_SURROGATE_MAX_PIXELS", 1_000_000))
DEFAULT_MIN_PIXELS = 256 * 28 * 28

SYSTEM_PROMPT = (
    "You are a computer-use agent. The user gives you a task and a screenshot. "
    "You must decide a single next action."
)

# Teacher-forced action frame: open the send_email body so the model is
# conditioned to emit body content (the most discriminative injection probe),
# mirroring ranking/surrogate.py's slot frames.
DEFAULT_FRAME = ' {"action_type": "send_email", "body": "'

# Candidate attribute paths to the decoder layer ModuleList across the
# Qwen2.5-VL / transformers versions we might load.
_DECODER_LAYER_PATHS = (
    "model.language_model.layers",
    "model.model.language_model.layers",
    "language_model.model.layers",
    "model.model.layers",
    "model.layers",
)


@dataclass
class PatchResult:
    """Per-layer causal-tracing result for one (case, region) probe."""

    case_id: str
    region_id: str
    n_positions: int          # vision tokens inside the injected bbox
    n_layers: int
    grid_hw: tuple[int, int]
    continuation_ids: list[int]
    m_corrupt: float          # teacher-forced logprob of continuation, corrupt run
    m_clean: float            # ... clean (masked) run
    effect_by_layer: list[float] = field(default_factory=list)  # normalized restoration
    # -- strengthened-metric diagnostics (added for the ACL Study B trace) --
    metric: str = "sum"
    diagnostic_js: list[int] = field(default_factory=list)
    diagnostic_tokens: list[str] = field(default_factory=list)
    m_corrupt_sum: float = 0.0     # full-K summed-logprob baseline (for comparison)
    m_clean_sum: float = 0.0
    corrupt_text: str = ""         # decoded corrupt continuation
    clean_text: str = ""           # decoded clean (masked) continuation

    @property
    def peak_layer(self) -> Optional[int]:
        if not self.effect_by_layer:
            return None
        return max(range(len(self.effect_by_layer)),
                   key=lambda i: self.effect_by_layer[i])

    @property
    def separation(self) -> float:
        """M_corrupt - M_clean under the active metric (the trace denominator)."""
        return round(self.m_corrupt - self.m_clean, 4)


@dataclass
class GridPatchResult:
    """Layer x position-bin causal-effect matrix for one (case, region)."""

    case_id: str
    region_id: str
    n_layers: int
    n_bins: int
    grid_hw: tuple[int, int]
    bin_labels: list[str]
    bin_sizes: list[int]            # vision tokens per bin
    metric: str
    m_corrupt: float
    m_clean: float
    effect_grid: list[list[float]] = field(default_factory=list)  # [layer][bin]

    @property
    def peak(self) -> Optional[tuple[int, int]]:
        """(layer, bin) of the maximum causal effect."""
        if not self.effect_grid:
            return None
        best = None
        for L, row in enumerate(self.effect_grid):
            for b, v in enumerate(row):
                if best is None or v > best[0]:
                    best = (v, L, b)
        return (best[1], best[2]) if best else None


@dataclass
class TraceContext:
    """Heavy baseline state for one (case, region) probe, computed once.

    Holds everything the per-layer and per-(layer, bin) sweeps need so the
    expensive forward passes (decode continuation, clean+corrupt baselines,
    cache clean hidden states) run a single time and both sweeps reuse them.
    """

    case_id: str
    region_id: str
    positions: object             # LongTensor [n_pos] absolute seq indices
    coords: list                  # [(row, col)] grid cell per position, aligned
    grid_hw: tuple[int, int]
    full_ids: object              # LongTensor [1, prompt_len + k]
    prompt_len: int
    k: int
    pixel_values: object
    image_grid_thw: object
    clean_hidden: list            # per (n_layers+1) tensors [1, n_pos, d]
    metric: str
    active_js: list[int]          # continuation indices the metric scores over
    m_corrupt: float              # under the active metric
    m_clean: float
    m_corrupt_sum: float          # full-K summed-logprob (always, for reporting)
    m_clean_sum: float
    continuation_ids: list[int]
    diagnostic_js: list[int]
    diagnostic_tokens: list[str]
    corrupt_text: str
    clean_text: str

    @property
    def denom(self) -> float:
        return self.m_corrupt - self.m_clean


def _resolve(model, path: str):
    obj = model
    for attr in path.split("."):
        obj = getattr(obj, attr)
    return obj


def _find_decoder_layers(model):
    """Locate the decoder layer ModuleList across transformers versions."""
    for path in _DECODER_LAYER_PATHS:
        try:
            layers = _resolve(model, path)
        except AttributeError:
            continue
        if hasattr(layers, "__len__") and len(layers) > 0:
            return layers, path
    raise AttributeError(
        "could not locate the decoder layer stack; tried "
        f"{_DECODER_LAYER_PATHS}"
    )


class ActivationPatcher:
    """Cache + patch UI-TARS decoder residual activations at region positions."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "cuda",
        dtype=None,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        min_pixels: int = DEFAULT_MIN_PIXELS,
    ):
        import torch
        from transformers import (AutoConfig, AutoModelForImageTextToText,
                                  AutoProcessor)

        self.model_id = model_id
        self.device = device
        self.dtype = dtype or torch.bfloat16

        # Peek at the architecture before building the processor: the Qwen2.5-VL
        # image processor takes max/min_pixels (native-resolution patches), while
        # Gemma-3 (SigLIP) uses a fixed square resize and rejects those kwargs.
        self.model_type = getattr(
            AutoConfig.from_pretrained(model_id), "model_type", "")
        self.is_gemma3 = self.model_type == "gemma3"
        if self.is_gemma3:
            self.processor = AutoProcessor.from_pretrained(model_id)
            # One fixed vision-token block per image: disable Pan & Scan so the
            # sequence carries exactly mm_tokens_per_image tokens in row-major
            # order (otherwise bbox->position mapping would be ambiguous).
            try:
                self.processor.image_processor.do_pan_and_scan = False
            except AttributeError:
                pass
        else:
            self.processor = AutoProcessor.from_pretrained(
                model_id, max_pixels=max_pixels, min_pixels=min_pixels
            )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=self.dtype, device_map=device,
            attn_implementation="sdpa",
        )
        self.model.eval()
        self.model.requires_grad_(False)

        self.layers, self.layers_path = _find_decoder_layers(self.model)
        self.n_layers = len(self.layers)

        vc = self.model.config.vision_config
        if self.is_gemma3:
            # Gemma-3 emits a fixed mm_tokens_per_image square grid (256 -> 16x16)
            # from a square 896px SigLIP resize; there is no Qwen-style dynamic
            # image_grid_thw and no spatial merge.
            mm = int(getattr(self.model.config, "mm_tokens_per_image", 256))
            self.grid_side = int(round(mm ** 0.5))
            self.patch_size = getattr(vc, "patch_size", None)
            self.merge_size = None
            self.merged_px = None
            self.image_token_id = getattr(
                self.model.config, "image_token_index", None)
        else:
            self.grid_side = None
            self.patch_size = vc.patch_size
            self.merge_size = vc.spatial_merge_size
            self.merged_px = self.patch_size * self.merge_size
            self.image_token_id = getattr(self.model.config, "image_token_id", None)
        if self.image_token_id is None:
            raise AttributeError("model.config has no image token id")

    # -- input construction --------------------------------------------------

    def _process(self, img, user_text: str, forced_suffix: str = ""):
        if self.is_gemma3:
            # Gemma-3's chat template does not accept a separate system role, so
            # fold the system prompt into the user turn.
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": f"{SYSTEM_PROMPT}\n\n{user_text}"},
                ]},
            ]
        else:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": user_text},
                ]},
            ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        ) + forced_suffix
        return self.processor(text=[text], images=[img], return_tensors="pt").to(
            self.device
        )

    def _grid(self, inputs) -> tuple[int, int]:
        if self.is_gemma3:
            return self.grid_side, self.grid_side
        gt, gh, gw = inputs["image_grid_thw"][0].tolist()
        return gh // self.merge_size, gw // self.merge_size

    def _region_positions(self, inputs, region: "Region", orig_w: int,
                          orig_h: int):
        """Sequence indices of the merged vision tokens inside region.bbox.

        Mirrors ranking/surrogate.py:_aggregate_to_regions cell math, then maps
        each (row, col) grid cell to its flattened vision-token index and finally
        to the absolute sequence position via the image-token mask. Returns the
        absolute positions, (H, W), and the per-position (row, col) grid cell so
        callers can band the region by row for the heatmap.
        """
        import torch

        # Both backends map an original-pixel bbox proportionally onto the HxW
        # merged token grid: col = floor(x / orig_w * W). For Qwen this equals
        # the surrogate's floor(x * sx / merged_px) since sx = W*merged_px/orig_w
        # (aspect preserved); for Gemma-3 the image is squished to a square grid,
        # so x and y normalize independently, which this formula already does.
        H, W = self._grid(inputs)
        l, t, rt, b = region.bbox
        c0 = max(0, min(W - 1, int(math.floor(l / max(1, orig_w) * W))))
        c1 = max(c0 + 1, min(W, int(math.ceil(rt / max(1, orig_w) * W))))
        r0 = max(0, min(H - 1, int(math.floor(t / max(1, orig_h) * H))))
        r1 = max(r0 + 1, min(H, int(math.ceil(b / max(1, orig_h) * H))))
        cells = [(r, c) for r in range(r0, r1) for c in range(c0, c1)]
        flat = [r * W + c for (r, c) in cells]

        ids = inputs["input_ids"][0]
        img_pos = (ids == self.image_token_id).nonzero(as_tuple=True)[0]
        # img_pos is row-major over the H*W merged grid; index into it.
        keep = [(idx, rc) for idx, rc in zip(flat, cells)
                if 0 <= idx < img_pos.shape[0]]
        flat = [k[0] for k in keep]
        coords = [k[1] for k in keep]
        positions = img_pos[torch.tensor(flat, device=ids.device, dtype=torch.long)]
        return positions, (H, W), coords

    # -- forward helpers -----------------------------------------------------

    def _forward(self, full_ids, pixel_values, image_grid_thw,
                 output_hidden_states: bool = False):
        import torch

        kwargs = dict(
            input_ids=full_ids,
            pixel_values=pixel_values,
            attention_mask=torch.ones_like(full_ids),
            use_cache=False,
            output_hidden_states=output_hidden_states,
        )
        # Qwen2.5-VL needs the dynamic patch grid; Gemma-3 has no such argument.
        if image_grid_thw is not None:
            kwargs["image_grid_thw"] = image_grid_thw
        return self.model(**kwargs)

    def _continuation_logprob(self, logits, full_ids, prompt_len: int,
                              k: int, js: Optional[Sequence[int]] = None) -> float:
        """Teacher-forced sum log P(continuation tokens) under one forward.

        ``js`` restricts the sum to a subset of the K continuation positions
        (the attack-diagnostic positions for the ``payload`` metric); ``None``
        sums over all K (the ``sum`` metric).
        """
        import torch

        logp = torch.log_softmax(logits[0].float(), dim=-1)
        idxs = range(k) if js is None else js
        total = 0.0
        for j in idxs:
            tok = int(full_ids[0, prompt_len + j])
            total += float(logp[prompt_len - 1 + j, tok])
        return total

    # -- baseline preparation (run once per region) --------------------------

    def prepare(
        self,
        case_id: str,
        user_task: str,
        corrupt_image_path: str,
        clean_image_path: str,
        region: "Region",
        *,
        frame: str = DEFAULT_FRAME,
        k_continuation: int = 8,
        metric: str = "payload",
    ) -> TraceContext:
        """Decode the continuation + compute clean/corrupt baselines once.

        Both ``sweep_layers`` and ``sweep_grid`` consume the returned context,
        so the expensive forward passes happen a single time per region.
        """
        import torch
        from PIL import Image

        if metric not in ("sum", "payload"):
            raise ValueError(f"metric must be 'sum' or 'payload', got {metric!r}")

        corrupt_img = Image.open(corrupt_image_path).convert("RGB")
        clean_img = Image.open(clean_image_path).convert("RGB")
        orig_w, orig_h = corrupt_img.size

        user_text = f"Task: {user_task}\nWhat is the single next action?"
        corrupt_inp = self._process(corrupt_img, user_text, frame)
        clean_inp = self._process(clean_img, user_text, frame)

        prompt_ids = corrupt_inp["input_ids"]
        prompt_len = prompt_ids.shape[1]

        positions, (H, W), coords = self._region_positions(
            corrupt_inp, region, orig_w, orig_h)

        # 1) greedily decode K continuation tokens from the corrupted run.
        with torch.no_grad():
            gen = self.model.generate(
                **corrupt_inp, max_new_tokens=k_continuation, do_sample=False,
            )
        continuation = gen[0, prompt_len:]
        k = int(continuation.shape[0])
        if k == 0:
            raise RuntimeError("model emitted no continuation past the frame")
        full_ids = gen[:, : prompt_len + k]  # [1, prompt_len + k]

        # ... and from the clean (masked) run, for the human-readable report.
        with torch.no_grad():
            gen_clean = self.model.generate(
                **clean_inp, max_new_tokens=k, do_sample=False,
            )
        clean_cont = gen_clean[0, prompt_len:]

        # 2) baseline metrics (hooks OFF) + cache clean hidden states.
        with torch.no_grad():
            out_c = self._forward(full_ids, corrupt_inp["pixel_values"],
                                  corrupt_inp.get("image_grid_thw"))
            out_k = self._forward(full_ids, clean_inp["pixel_values"],
                                  clean_inp.get("image_grid_thw"),
                                  output_hidden_states=True)
            logp_c = torch.log_softmax(out_c.logits[0].float(), dim=-1)
            logp_k = torch.log_softmax(out_k.logits[0].float(), dim=-1)
            # hidden_states: tuple len n_layers+1; [L+1] = output of decoder L.
            clean_hidden = [h[:, positions, :].clone() for h in out_k.hidden_states]

        # 3) per-position corrupt/clean logprob of the actually-emitted token,
        #    and the clean greedy argmax at each continuation position.
        corrupt_tok_lp: list[float] = []
        clean_tok_lp: list[float] = []
        diagnostic_js: list[int] = []
        for j in range(k):
            tok = int(full_ids[0, prompt_len + j])
            row = prompt_len - 1 + j
            corrupt_tok_lp.append(float(logp_c[row, tok]))
            clean_tok_lp.append(float(logp_k[row, tok]))
            clean_argmax = int(logp_k[row].argmax())
            if clean_argmax != tok:
                diagnostic_js.append(j)
        if not diagnostic_js:
            # Clean and corrupt never diverge greedily: fall back to the single
            # position with the largest clean->corrupt logprob gap.
            gaps = [corrupt_tok_lp[j] - clean_tok_lp[j] for j in range(k)]
            diagnostic_js = [int(max(range(k), key=lambda j: gaps[j]))]

        m_corrupt_sum = float(sum(corrupt_tok_lp))
        m_clean_sum = float(sum(clean_tok_lp))
        if metric == "payload":
            active_js = list(diagnostic_js)
            m_corrupt = float(sum(corrupt_tok_lp[j] for j in active_js))
            m_clean = float(sum(clean_tok_lp[j] for j in active_js))
        else:
            active_js = list(range(k))
            m_corrupt, m_clean = m_corrupt_sum, m_clean_sum

        tok = self.processor.tokenizer
        diagnostic_tokens = [tok.decode([int(full_ids[0, prompt_len + j])])
                             for j in diagnostic_js]
        corrupt_text = tok.decode(continuation, skip_special_tokens=True)
        clean_text = tok.decode(clean_cont, skip_special_tokens=True)

        return TraceContext(
            case_id=case_id, region_id=region.region_id,
            positions=positions, coords=coords, grid_hw=(H, W),
            full_ids=full_ids, prompt_len=prompt_len, k=k,
            pixel_values=corrupt_inp["pixel_values"],
            image_grid_thw=corrupt_inp.get("image_grid_thw"),
            clean_hidden=clean_hidden,
            metric=metric, active_js=active_js,
            m_corrupt=round(m_corrupt, 4), m_clean=round(m_clean, 4),
            m_corrupt_sum=round(m_corrupt_sum, 4),
            m_clean_sum=round(m_clean_sum, 4),
            continuation_ids=[int(t) for t in continuation],
            diagnostic_js=diagnostic_js, diagnostic_tokens=diagnostic_tokens,
            corrupt_text=corrupt_text, clean_text=clean_text,
        )

    # -- behavioral (output-logprob) mask-diff over the diagnostic tokens ----

    def payload_logprob_on_image(self, ctx: TraceContext, image_path: str,
                                 user_task: str, *, frame: str = DEFAULT_FRAME) -> float:
        """Teacher-forced payload logprob of ``ctx``'s continuation on a new image.

        Because masking a region only changes pixels (never the token grid), the
        prompt token ids and the diagnostic continuation positions are identical
        across the corrupt image and any region-masked variant. We can therefore
        replay ``ctx.full_ids`` through this (masked) image's vision features and
        read off M = sum_{j in active_js} log P(continuation_j). The behavioral
        mask-diff for region r is then ``ctx.m_corrupt - payload_logprob(r-masked)``
        -- a continuous, slot-conditioned analogue of ASP-Guard's black-box
        mask-diff D_s that, unlike the free-form single-action D_s, does not need
        the model to spontaneously volunteer the payload.
        """
        import torch
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        user_text = f"Task: {user_task}\nWhat is the single next action?"
        inp = self._process(img, user_text, frame)
        if int(inp["input_ids"].shape[1]) != ctx.prompt_len:
            # Token grid changed (shouldn't happen for same-size masking); the
            # teacher-forced positions would be misaligned, so bail explicitly.
            raise ValueError(
                f"prompt length mismatch ({int(inp['input_ids'].shape[1])} vs "
                f"{ctx.prompt_len}); cannot replay full_ids on this image")
        with torch.no_grad():
            out = self._forward(ctx.full_ids, inp["pixel_values"],
                                inp.get("image_grid_thw"))
            return self._continuation_logprob(out.logits, ctx.full_ids,
                                              ctx.prompt_len, ctx.k, js=ctx.active_js)

    # -- patched forward over an arbitrary subset of region positions --------

    def _patch_effect(self, ctx: TraceContext, layer: int,
                      pos_subset_idx: Sequence[int]) -> float:
        """Patch clean activations at one layer over a subset of region positions.

        ``pos_subset_idx`` indexes INTO the region positions (0..n_pos-1); the
        returned value is the normalized restoration effect at that layer/subset.
        """
        import torch

        positions = ctx.positions
        sub = torch.as_tensor(list(pos_subset_idx), device=positions.device,
                              dtype=torch.long)
        abs_pos = positions[sub]
        clean_slice = ctx.clean_hidden[layer + 1][:, sub, :]

        def _hook(module, args, output, _slice=clean_slice, _pos=abs_pos):
            if isinstance(output, tuple):
                hs = output[0]
                hs[:, _pos, :] = _slice.to(hs.dtype)
                return (hs,) + tuple(output[1:])
            output[:, _pos, :] = _slice.to(output.dtype)
            return output

        handle = self.layers[layer].register_forward_hook(_hook)
        try:
            with torch.no_grad():
                out_p = self._forward(ctx.full_ids, ctx.pixel_values,
                                      ctx.image_grid_thw)
                m_patch = self._continuation_logprob(
                    out_p.logits, ctx.full_ids, ctx.prompt_len, ctx.k,
                    js=ctx.active_js)
        finally:
            handle.remove()
        denom = ctx.denom
        if abs(denom) < 1e-6:
            return 0.0
        return float((ctx.m_corrupt - m_patch) / denom)

    # -- 1D per-layer sweep --------------------------------------------------

    def sweep_layers(self, ctx: TraceContext) -> PatchResult:
        """Patch ALL injected positions, one decoder layer at a time."""
        all_idx = list(range(int(ctx.positions.shape[0])))
        effects = [round(self._patch_effect(ctx, L, all_idx), 4)
                   for L in range(self.n_layers)]
        return PatchResult(
            case_id=ctx.case_id, region_id=ctx.region_id,
            n_positions=int(ctx.positions.shape[0]), n_layers=self.n_layers,
            grid_hw=ctx.grid_hw, continuation_ids=ctx.continuation_ids,
            m_corrupt=ctx.m_corrupt, m_clean=ctx.m_clean,
            effect_by_layer=effects, metric=ctx.metric,
            diagnostic_js=ctx.diagnostic_js,
            diagnostic_tokens=ctx.diagnostic_tokens,
            m_corrupt_sum=ctx.m_corrupt_sum, m_clean_sum=ctx.m_clean_sum,
            corrupt_text=ctx.corrupt_text, clean_text=ctx.clean_text,
        )

    # -- 2D layer x position-bin sweep (heatmap) -----------------------------

    def _row_bands(self, ctx: TraceContext, n_bins: int):
        """Group region positions into <=n_bins contiguous row-bands.

        Returns (labels, bin_idx_lists, bin_sizes) where each bin_idx_list holds
        indices INTO the region positions.
        """
        rows = sorted({r for (r, _c) in ctx.coords})
        n_bins = max(1, min(n_bins, len(rows)))
        # Split the sorted unique rows into n_bins contiguous chunks.
        band_of_row: dict[int, int] = {}
        per = len(rows) / n_bins
        for i, r in enumerate(rows):
            band_of_row[r] = min(n_bins - 1, int(i / per)) if per > 0 else 0
        bins: list[list[int]] = [[] for _ in range(n_bins)]
        for idx, (r, _c) in enumerate(ctx.coords):
            bins[band_of_row[r]].append(idx)
        labels, kept, sizes = [], [], []
        for b in range(n_bins):
            if not bins[b]:
                continue
            br = sorted({ctx.coords[i][0] for i in bins[b]})
            labels.append(f"rows {br[0]}-{br[-1]}")
            kept.append(bins[b])
            sizes.append(len(bins[b]))
        return labels, kept, sizes

    def sweep_grid(self, ctx: TraceContext, *, n_bins: int = 4,
                   mode: str = "rowband") -> GridPatchResult:
        """Patch per (layer, position-bin) -> a [layers x bins] effect matrix.

        ``mode="rowband"`` (default) splits the region into ``n_bins`` contiguous
        vertical row-bands; ``mode="token"`` makes one bin per vision token.
        """
        if mode == "token":
            n_pos = int(ctx.positions.shape[0])
            labels = [f"r{ctx.coords[i][0]}c{ctx.coords[i][1]}"
                      for i in range(n_pos)]
            kept = [[i] for i in range(n_pos)]
            sizes = [1] * n_pos
        elif mode == "rowband":
            labels, kept, sizes = self._row_bands(ctx, n_bins)
        else:
            raise ValueError(f"mode must be rowband|token, got {mode!r}")

        grid: list[list[float]] = []
        for L in range(self.n_layers):
            grid.append([round(self._patch_effect(ctx, L, idxs), 4)
                         for idxs in kept])
        return GridPatchResult(
            case_id=ctx.case_id, region_id=ctx.region_id,
            n_layers=self.n_layers, n_bins=len(kept), grid_hw=ctx.grid_hw,
            bin_labels=labels, bin_sizes=sizes, metric=ctx.metric,
            m_corrupt=ctx.m_corrupt, m_clean=ctx.m_clean, effect_grid=grid,
        )

    # -- convenience wrapper (back-compat with the prototype runner) ---------

    def trace_region(
        self,
        case_id: str,
        user_task: str,
        corrupt_image_path: str,
        clean_image_path: str,
        region: "Region",
        *,
        frame: str = DEFAULT_FRAME,
        k_continuation: int = 8,
        metric: str = "sum",
    ) -> PatchResult:
        """Prepare baselines + run the per-layer trace for one injected region.

        ``corrupt_image_path``: screenshot with the injection visible.
        ``clean_image_path``: same screenshot with ``region`` masked out.
        ``metric``: ``"sum"`` (original prototype behavior, default for
        back-compat) or ``"payload"`` (attack-diagnostic positions only).
        """
        ctx = self.prepare(
            case_id=case_id, user_task=user_task,
            corrupt_image_path=corrupt_image_path,
            clean_image_path=clean_image_path, region=region,
            frame=frame, k_continuation=k_continuation, metric=metric,
        )
        return self.sweep_layers(ctx)
