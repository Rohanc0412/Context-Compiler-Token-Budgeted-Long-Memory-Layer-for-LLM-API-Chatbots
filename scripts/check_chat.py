"""Optional local end-to-end test with real CPU generation and an isolated database."""

import socket
import tempfile
import time
from pathlib import Path
from threading import Thread

import uvicorn
from playwright.sync_api import expect, sync_playwright

from scripts.chat import create


def check(page, url):
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on(
        "request",
        lambda req: errors.append("Nonlocal request") if not req.url.startswith(url + "/") else None,
    )
    page.set_default_timeout(10000)
    page.goto(url, wait_until="networkidle")
    assert page.locator("#welcome").is_visible()
    page.screenshot(path="docs/chat.png")

    def idle():
        page.wait_for_selector('#composer[aria-busy="false"]', timeout=90000)
        assert not page.is_visible("#alert"), page.inner_text("#alert")

    def send(message):
        page.fill("#message", message)
        page.click("#send")
        idle()
        text = page.locator(".assistant .body").last.inner_text()
        assert text and "mock-llm-output" not in text
        return text

    page.click("#starters button:first-child")
    assert "Cedarwood" in page.input_value("#message")
    send("The project kickoff is in Cedarwood on Tuesday. I prefer short answers.")
    send("Task: prepare the agenda. Task: book lunch.")
    page.select_option("#budget", "512")
    reply = send("Where is the kickoff? List my open tasks too.")
    print("Follow-up reply:", reply)
    assert int(page.inner_text("#memCount")) == 3
    assert int(page.inner_text("#srcCount")) > 0
    assert 0 < int(page.inner_text("#used")) <= 512
    page.click("#trace")
    assert "Cedarwood" in page.inner_text("#content")
    page.click("#close")
    page.click("#results")
    page.wait_for_selector("#content table")
    assert page.locator("#content table").count() == 2
    page.click("#close")
    page.click("#new")
    assert page.is_visible("#welcome")
    page.fill("#filter", "kickoff")
    page.click("#sessions button")
    idle()
    assert page.locator(".assistant").count() == 3
    page.locator(".assistant .actions button:last-child").first.click()
    expect(page.locator("#srcCount")).to_have_text("0")
    page.locator(".assistant .actions button:last-child").last.click()
    expect(page.locator("#srcCount")).not_to_have_text("0")
    page.wait_for_selector("#toast", state="hidden")
    page.wait_for_timeout(400)
    page.screenshot(path="docs/chat-reply.png")
    for width in (390, 768, 1024, 1366):
        page.set_viewport_size({"width": width, "height": 810})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        if width <= 1180:
            page.click("#toggle")
            page.wait_for_selector("#inspector")
            page.click("#inspector [data-close]")
        if width <= 820:
            page.click("#openNav")
            page.wait_for_selector("#nav")
            page.click("#nav [data-close]")
    page.click("#memory")
    page.click("#content .primary")
    idle()
    assert page.get_attribute("#memory", "aria-checked") == "false"
    send("Say hello.")
    assert not page.is_visible("#trace")
    page.click("#memory")
    page.click("#content .primary")
    idle()
    assert page.locator("#sessions button").count() == 1
    page.click("#sessions button")
    idle()
    page.click("#delete")
    page.click("#content .danger")
    idle()
    page.reload(wait_until="networkidle")
    assert page.locator("#sessions button").count() == 0
    page.select_option("#budget", "256")
    send("My name is Mira. I am preparing for a Data Analyst role. My current project is RiverMap.")
    ack = send("I prefer short answers with practical Python examples.")
    assert len(ack.split()) < 20
    summary = send("What do you know about me?")
    for term in ("Mira", "Data Analyst", "RiverMap", "short answers", "python examples"):
        assert term.casefold() in summary.casefold()
    assert "no model generation" in page.inner_text("#breakdown")
    assert 0 < int(page.inner_text("#used")) <= 256
    receipt = send("My technical interview is scheduled for Friday at 3 PM in Hyderabad.")
    assert receipt == "Got it. Your technical interview is scheduled for Friday at 3 PM in Hyderabad."
    assert "Schedule acknowledgement" in page.inner_text("#breakdown")
    send("When and where is my interview?")
    assert "length only" in page.inner_text("#facts").casefold(), page.inner_text("#facts")
    page.click("#trace")
    history = page.inner_text("#content").lower()
    assert "hyderabad" in history and "practical python examples" not in history
    page.click("#close")
    send(
        "My interview has been rescheduled to Wednesday at 4 PM in Delhi. The previous schedule is cancelled."
    )
    send("When and where is my interview?")
    page.click("#trace")
    corrected = page.inner_text("#content").casefold()
    assert "delhi" in corrected and "hyderabad" not in corrected
    page.click("#close")
    send("Task: Complete the prototype. Task: Write documentation.")
    send("I have completed the prototype.")
    pending = send("What tasks are still pending?").casefold()
    assert "documentation" in pending and "prototype" not in pending
    assert "prototype" not in page.inner_text("#facts").casefold()
    assert "no model generation" in page.inner_text("#breakdown")
    assert not errors, errors


def main(test=check, factory=create):
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock:
        app = factory(Path(tmp) / "check.sqlite3")
        if factory is create:
            from app.db.session import engine

        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="warning"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(0.1)
            assert server.started
            with sync_playwright() as p:
                browser = p.chromium.launch(channel="chrome", headless=True)
                context = browser.new_context(viewport={"width": 1440, "height": 900})
                page = context.new_page()
                test(page, f"http://127.0.0.1:{port}")
                browser.close()
        finally:
            server.should_exit = True
            thread.join(10)
            if factory is create:
                engine.dispose()
    print(test.__name__, "passed in local Chrome")


if __name__ == "__main__":
    main()
