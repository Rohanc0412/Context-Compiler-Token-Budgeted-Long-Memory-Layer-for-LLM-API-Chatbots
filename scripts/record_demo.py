"""Capture the real comparison UI and aggregate report in a private disposable Chrome context."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from playwright.sync_api import sync_playwright

from scripts.experiments import ROOT
from scripts.local_instance import instance

CAPTIONS = [
    (0, 8, "A long conversation can exceed the available prompt. Which messages should stay?"),
    (8, 16, "The first message names the launch. Later messages discuss workshop supplies."),
    (16, 25, "Both strategies get 256 input tokens and the same local Qwen model."),
    (25, 36, "Compare the replies. Can either one recover the name Periwinkle?"),
    (36, 46, "Open the evidence. The selection is traceable to an earlier user message."),
    (46, 55, "Now change a meeting from Friday in Bristol to Tuesday in York."),
    (55, 65, "Inspect both replies. Seeing two different dates can make a correction harder to follow."),
    (
        65,
        76,
        "A limitation appeared in development. V2 kept 72 of 100 previous replies intact. Recent kept 89.",
    ),
    (
        76,
        87,
        "Reference overlap measures shared words. Independent judgment is still needed for correctness.",
    ),
    (87, 96, "These controlled cases test corrections, missing facts and distant recall separately."),
    (96, 106, "Queueing adds latency. This is a single-machine load test with short outputs."),
    (106, 115, "The current policy stays enabled. Use Compare to inspect v2 without saving either reply."),
]


def timestamp(t):
    return f"00:{t // 60:02d}:{t % 60:02d}.000"


def capture(folder):
    with instance(folder) as (client, _, _), sync_playwright() as playwright:
        url = str(client.base_url).rstrip("/")
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        viewport = {"width": 1280, "height": 850}
        context = browser.new_context(
            viewport=viewport, record_video_dir=str(folder), record_video_size=viewport
        )
        page = context.new_page()
        start = perf_counter()

        def until(s):
            page.wait_for_timeout(max(0, int(1000 * (s - perf_counter() + start))))

        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "request",
            lambda r: errors.append("nonlocal") if not r.url.startswith((url + "/", "file:")) else None,
        )
        page.goto(url, wait_until="networkidle")
        until(3)
        page.click("#compare")
        page.wait_for_selector('#cmpExample option[value="recall"]', state="attached")
        page.select_option("#cmpStrategy", "adaptive_v2")
        page.select_option("#cmpBudget", "256")
        until(8)
        page.click("#cmpHistory summary")
        until(16)
        page.click("#cmpHistory summary")
        page.click("#cmpRun")
        page.wait_for_selector("#cmpPair", timeout=45000)
        until(34)
        target = page.locator("#cmpSources summary").filter(has_text="Message 1 · user").first
        target.click()
        page.eval_on_selector("#comparison", "node=>node.scrollTop=295")
        assert "Periwinkle" in page.inner_text("#cmpSources")
        until(46)
        page.eval_on_selector("#comparison", "node=>node.scrollTop=0")
        page.select_option("#cmpExample", "correction")
        page.click("#cmpHistory summary")
        until(51)
        page.click("#cmpHistory summary")
        page.click("#cmpRun")
        page.wait_for_selector("#cmpPair", timeout=45000)
        until(60)
        page.locator("#cmpB summary").first.click()
        page.eval_on_selector("#comparison", "node=>node.scrollTop=330")
        until(65)
        page.goto((ROOT / "docs/portfolio.html").resolve().as_uri())
        page.locator("#answers").evaluate("e=>e.scrollIntoView()")
        until(87)
        page.locator("#fixtures").evaluate("e=>e.scrollIntoView()")
        until(96)
        page.locator("#load").evaluate("e=>e.scrollIntoView()")
        until(106)
        page.goto(url)
        page.click("#compare")
        page.select_option("#cmpStrategy", "adaptive_v2")
        until(112)
        page.keyboard.press("Escape")
        until(116)
        video = page.video
        context.close()
        browser.close()
        assert not errors, errors
        return video.path()


def main():
    docs = ROOT / "docs"
    dest = docs / "walkthrough.mp4"
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise SystemExit("Install local ffmpeg before recording")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / ".isolated").touch()
        raw = capture(folder)
        track = "WEBVTT\n\n" + "".join(
            f"{timestamp(a)} --> {timestamp(b)}\n{text}\n\n" for a, b, text in CAPTIONS
        )
        (folder / "demo.vtt").write_text(track, encoding="utf8")
        out = folder / "demo.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-i",
                str(raw),
                "-vf",
                "pad=1280:950:0:0:color=0x103c34,subtitles=demo.vtt:force_style='FontName=Segoe UI,FontSize=8,PrimaryColour=&HFFFFFF,Outline=0,Shadow=0,MarginV=10'",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-threads",
                "4",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-an",
                "-movflags",
                "+faststart",
                str(out),
            ],
            cwd=folder,
            check=True,
        )
        duration = float(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)]
            )
        )
        assert 113 <= duration <= 120, duration
        shutil.copyfile(out, dest)
        (docs / "walkthrough.vtt").write_text(track, encoding="utf8")
        (docs / "walkthrough.md").write_text(
            "# Local comparison walkthrough\n\n"
            + "".join(f"* {a // 60}:{a % 60:02d} — {text}\n" for a, b, text in CAPTIONS),
            encoding="utf8",
        )
        print(round(duration, 2), "seconds", dest.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
