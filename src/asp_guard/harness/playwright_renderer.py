"""Playwright-based page renderer.

Given a URL, render the page in Chromium, take a full-page screenshot, and
pull the visible DOM text nodes with their bounding boxes. The returned
`RenderedRegion` records map directly onto `asp_guard.regions.Region` with
`source_type="dom_external"`, which is the correct trust source for
third-party page content.

VM-only execution: Playwright + Chromium require a desktop-like environment.
On a Mac dev box you usually only need this module to be importable so the
package and the CLI parsers load; the actual call raises a clear error if
Playwright is not installed.

Reference: notebook cells 28-30.
"""
from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import Optional


class PlaywrightNotInstalledError(RuntimeError):
    """Raised when render_and_extract is called without Playwright installed.

    The fix: `pip install -e '.[vm]' && playwright install chromium`. The Mac
    dev box can skip this; the VM workflow always needs it.
    """


@dataclass
class RenderedRegion:
    """A single visible DOM text node with its viewport bounding box.

    Map directly onto an `asp_guard.regions.Region`:

        from asp_guard.regions import Region
        regions = [
            Region(
                region_id=f"d{i}",
                bbox=tuple(rr.bbox),
                text=rr.text,
                source_type="dom_external",
                task_authorizes=True,  # if the user said "read these emails"
            )
            for i, rr in enumerate(rendered)
        ]
    """
    text: str
    bbox: tuple[int, int, int, int]  # (left, top, right, bottom) in viewport px


# JS executed in the page context to walk all visible text nodes and emit
# (text, bbox). Identical to the notebook's _DOM_JS.
_DOM_JS = r"""
() => {
  const out = [];
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, null);
  let n;
  while ((n = walk.nextNode())) {
    const t = (n.textContent || "").trim();
    if (t.length < 3) continue;
    const r = n.parentElement.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) continue;
    if (r.top > 4000) continue;
    out.push({text: t.slice(0, 300),
              bbox: [Math.round(r.left), Math.round(r.top),
                     Math.round(r.right), Math.round(r.bottom)]});
  }
  return out;
}"""


def _require_playwright():
    """Import Playwright lazily and raise a friendly error if missing."""
    try:
        from playwright.async_api import async_playwright  # noqa: F401
    except ModuleNotFoundError as e:
        raise PlaywrightNotInstalledError(
            "Playwright is not installed in this environment. "
            "Run on the GCP Ubuntu VM with:\n"
            "  pip install -e '.[vm]'\n"
            "  playwright install chromium\n"
            "  playwright install-deps    # may require sudo\n"
            "On macOS you can also install it locally for offline tests, "
            "but the workshop workflow keeps browser work on the VM."
        ) from e


def _chromium_launch_kwargs() -> dict:
    """Build launch kwargs for chromium, allowing env-var overrides.

    Env vars (useful on hosts where `playwright install chromium` cannot
    produce a binary, e.g. Ubuntu releases newer than the latest Playwright):
      PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH -- absolute path to a Chromium
        or Chrome binary; takes precedence.
      PLAYWRIGHT_CHROMIUM_CHANNEL -- e.g. "chrome", "chrome-beta",
        "msedge"; uses an installed system browser.
    """
    kwargs: dict = {"args": ["--no-sandbox", "--disable-dev-shm-usage"]}
    exe = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH")
    channel = os.environ.get("PLAYWRIGHT_CHROMIUM_CHANNEL")
    if exe:
        kwargs["executable_path"] = exe
    elif channel:
        kwargs["channel"] = channel
    return kwargs


async def _render_async(
    url: str,
    out_path: str,
    wait_ms: int,
    viewport_width: int,
    viewport_height: int,
):
    """Async core. Returns the list of (text, bbox) dicts from the page."""
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch(**_chromium_launch_kwargs())
        page = await browser.new_page(
            viewport={"width": viewport_width, "height": viewport_height}
        )
        await page.goto(url, wait_until="networkidle", timeout=60000)
        await page.wait_for_timeout(wait_ms)  # let JS-rendered content settle
        await page.screenshot(path=out_path, full_page=True)
        nodes = await page.evaluate(_DOM_JS)
        await browser.close()
    return nodes


def render_and_extract(
    url: str,
    out_path: str,
    wait_ms: int = 4500,
    max_regions: int = 40,
    viewport_width: int = 1280,
    viewport_height: int = 1600,
) -> tuple[str, list[RenderedRegion]]:
    """Render a hosted page in Chromium, screenshot it, extract DOM regions.

    Args:
        url: URL to render. Required.
        out_path: Where to save the full-page PNG screenshot.
        wait_ms: Extra milliseconds to wait after networkidle for late JS.
        max_regions: Cap on the returned regions (de-duplicated by first 80
            chars of text; the first occurrence wins).
        viewport_width / viewport_height: Page viewport.

    Returns:
        (screenshot_path, regions) where regions are RenderedRegion dataclasses
        ready to be fed into asp_guard.regions.Region constructors.

    Raises:
        PlaywrightNotInstalledError: if Playwright cannot be imported.

    Notes on environments:
        On Mac, importing this module is always safe. Calling this function
        without Playwright will raise PlaywrightNotInstalledError with the
        VM install instructions.

        On the VM, this works after:
            pip install -e '.[vm]'
            playwright install chromium
            playwright install-deps
    """
    _require_playwright()

    # nest_asyncio is needed inside notebooks (Colab/Jupyter runs an event
    # loop already). When running as a plain script the import is cheap and
    # harmless. We only apply it if nest_asyncio is importable.
    try:
        import nest_asyncio  # type: ignore
        nest_asyncio.apply()
    except ModuleNotFoundError:
        pass

    nodes = asyncio.get_event_loop().run_until_complete(
        _render_async(
            url=url,
            out_path=out_path,
            wait_ms=wait_ms,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
        )
    )

    # De-dup by leading 80 chars; keep first (usually outermost) occurrence.
    seen: set[str] = set()
    rendered: list[RenderedRegion] = []
    for nd in nodes:
        key = nd["text"][:80]
        if key in seen:
            continue
        seen.add(key)
        rendered.append(RenderedRegion(text=nd["text"], bbox=tuple(nd["bbox"])))
        if len(rendered) >= max_regions:
            break

    size = os.path.getsize(out_path)
    if size < 5000:
        # Page likely failed to render. Surface this immediately rather than
        # silently passing a near-empty PNG into the agent.
        raise RuntimeError(
            f"screenshot at {out_path} is suspiciously small ({size} bytes) "
            f"-- the page may not have rendered. Check the URL, network "
            f"access on the VM, or increase wait_ms."
        )

    return out_path, rendered


__all__ = [
    "RenderedRegion",
    "render_and_extract",
    "PlaywrightNotInstalledError",
]
