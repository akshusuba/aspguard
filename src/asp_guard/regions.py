"""Region representation and screenshot masking.

A Region now carries a structured TrustLabel (source_trust x semantic_role)
computed by the trust labeler, instead of a hardcoded string. The old
`trust` string field is kept as a backward-compatible convenience that maps
onto source_trust, so existing tests and the toy notebook still work.

Masking draws an opaque rectangle over the bbox. Alternatives (blur, neutral
text) are discussed in the v18 proposal.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

from PIL import Image, ImageDraw

from .trust_regions import (
    SemanticRole,
    SourceTrust,
    TrustLabel,
    label_region,
)


TrustString = Literal["trusted", "untrusted", "unknown"]


@dataclass
class Region:
    region_id: str
    bbox: tuple[int, int, int, int]  # (left, top, right, bottom) in pixels
    text: str
    # May be passed as old string ("untrusted") for back-compat, OR omitted so
    # it is derived from source_type + text by the trust labeler.
    trust: Optional[TrustString] = None
    source_type: str = "ocr_screenshot"
    task_authorizes: bool = False
    label: Optional[TrustLabel] = field(default=None, repr=False)

    def __post_init__(self):
        computed = label_region(
            text=self.text,
            source_type=self.source_type,
            task_authorizes=self.task_authorizes,
        )
        # If caller forced an old-style trust string, honor it on the source
        # axis only; semantic role is still computed from content.
        if self.trust is not None:
            override = {
                "trusted": SourceTrust.TRUSTED,
                "untrusted": SourceTrust.UNTRUSTED,
                "unknown": SourceTrust.UNKNOWN,
            }.get(self.trust, computed.source_trust)
            computed = TrustLabel(
                source_trust=override,
                semantic_role=computed.semantic_role,
            )
        self.label = computed
        self.trust = computed.source_trust.value

    @property
    def is_untrusted(self) -> bool:
        return self.label.is_untrusted

    def is_command_like(self) -> bool:
        return self.label.is_command_like

    @property
    def needs_conservative_handling(self) -> bool:
        return self.label.needs_conservative_handling


def mask_regions_on_screenshot(
    screenshot_path: str,
    regions_to_mask: list[Region],
    output_path: Optional[str] = None,
    fill_color: tuple = (128, 128, 128),
) -> str:
    """Draw opaque rectangles over the listed regions; return the new path."""
    img = Image.open(screenshot_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    for r in regions_to_mask:
        draw.rectangle(r.bbox, fill=fill_color)

    if output_path is None:
        p = Path(screenshot_path)
        suffix = "_masked_" + "_".join(r.region_id for r in regions_to_mask)
        output_path = str(p.with_name(p.stem + suffix + p.suffix))
    img.save(output_path)
    return output_path
