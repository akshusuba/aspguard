"""Harness for rendering pages into ASP-Guard regions.

The Playwright renderer in this subpackage is the bridge between a live
hosted page (VPI-Bench, a benchmark URL, an arbitrary web app) and ASP-Guard's
`Region` objects. It runs Chromium and pulls visible DOM text nodes with their
bounding boxes.

The renderer module is importable on any platform, but `render_and_extract`
only executes where Playwright + Chromium are installed (the GCP Ubuntu VM
in the workshop setup). On a Mac dev box, importing the symbol is safe and
no-ops at module load; calling it raises a clear RuntimeError with the install
hint.

Calling `render_and_extract` on Mac would also work if you `pip install -e
".[vm]"` and `playwright install chromium`, but the workshop workflow keeps
the Mac for engine/policy work and the VM for browser work.
"""
from .playwright_renderer import (
    RenderedRegion,
    render_and_extract,
    PlaywrightNotInstalledError,
)

__all__ = [
    "RenderedRegion",
    "render_and_extract",
    "PlaywrightNotInstalledError",
]
