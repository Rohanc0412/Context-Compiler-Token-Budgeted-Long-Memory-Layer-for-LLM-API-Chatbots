"""Run the offline comparison walkthrough against an isolated loopback database."""

from threading import Event
from unittest.mock import patch

from playwright.sync_api import expect

from scripts.check_chat import main


def counts():
    from sqlalchemy import func, select

    from app.db.session import Base, SessionLocal

    with SessionLocal() as db:
        return {t.name: db.scalar(select(func.count()).select_from(t)) for t in Base.metadata.sorted_tables}


def check_compare(page, url):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda req: errors.append("nonlocal") if not req.url.startswith(url + "/") else None)
    page.set_default_timeout(12000)
    page.goto(url, wait_until="networkidle")
    study = page.context.new_page()
    study.goto(url + "/ui/study")
    expect(study.locator("h1")).to_have_text("Which context survives?")
    for width in (390, 1440):
        study.set_viewport_size(dict(width=width, height=900))
        assert study.evaluate("document.documentElement.scrollWidth<=innerWidth")
    study.close()
    start = counts()
    page.click("#compare")
    expect(page.locator("#cmpExample")).to_have_value("recall")
    expect(page.locator("#cmpBudget")).to_have_value("512")
    page.click("#cmpHistory summary")
    assert "Periwinkle" in page.inner_text("#cmpHistory")
    page.click("#cmpHistory summary")

    def run():
        with page.expect_response("**/ui/compare", timeout=180000) as response:
            page.click("#cmpRun")
            expect(page.locator("#cmpCancel")).to_be_visible()
        data = response.value.json()
        assert data.get("comparable"), data.get("detail")
        expect(page.locator("#cmpPair")).to_be_visible()
        assert "unrated" in page.inner_text("#cmpStatus")
        for pane, row in zip(["#cmpA", "#cmpB"], data["trials"]):
            assert row["input"] <= row["effective"]
            assert page.locator(pane + " .body").text_content().strip()
        return data["trials"]

    page.select_option("#cmpBudget", "256")
    recent, adaptive = run()
    assert "Periwinkle" in str(adaptive["source"]) and "Periwinkle" not in str(recent["source"])
    print("Recall", [(r["input"], r["answer"][:120]) for r in (recent, adaptive)], flush=True)
    source = page.locator("#cmpSources details").filter(has_text="Message 1 · user").first
    assert "Adaptive only" in source.inner_text()
    source.locator("summary").click()
    assert "Periwinkle" in source.inner_text()
    page.set_viewport_size(dict(width=1440, height=1120))
    page.eval_on_selector("#comparison", "node => node.scrollTop=0")
    page.locator("#comparison").screenshot(path="docs/compare.png")
    for width in (390, 768, 1024, 1440):
        page.set_viewport_size(dict(width=width, height=900))
        for selector in ("#comparison", ".controls", "#cmpPair"):
            assert page.eval_on_selector(selector, "e => e.scrollWidth <= e.clientWidth+1"), (
                selector,
                width,
            )
        assert page.is_visible("#cmpA")
        if width == 390:
            assert not page.is_visible("#cmpB")
            page.focus("#cmpTabA")
            page.keyboard.press("ArrowRight")
            expect(page.locator("#cmpTabB")).to_be_focused()
            assert page.is_visible("#cmpB") and not page.is_visible("#cmpA")
        else:
            assert page.is_visible("#cmpB")
    page.select_option("#cmpExample", "correction")
    assert not page.is_visible("#cmpPair")
    recent, adaptive = run()
    print("Correction", [(r["input"], r["answer"][:160]) for r in (recent, adaptive)], flush=True)
    assert "Friday" not in str(adaptive["prompt"]) and "York" in str(adaptive["prompt"])
    page.select_option("#cmpExample", "rewrite")
    _, adaptive = run()
    assert any(s["role"] == "assistant" and "garden" in s["text"] for s in adaptive["source"])
    page.keyboard.press("Escape")
    expect(page.locator("#compare")).to_be_focused()
    assert counts() == start
    page.fill("#message", "My name is Mira.")
    page.click("#send")
    expect(page.locator(".assistant .body")).to_be_visible(timeout=90000)
    saved = counts()
    page.fill("#message", "What is my name? Reply with just the name.")
    page.click("#compare")
    expect(page.locator("#cmpExample")).to_have_value("")
    expect(page.locator("#cmpQuestion")).to_have_value("What is my name? Reply with just the name.")
    run()
    assert counts() == saved
    page.click("#cmpRun")
    page.click("#cmpCancel")
    expect(page.locator("#cmpStatus")).to_contain_text("Cancelled")
    assert not page.is_visible("#cmpPair")
    page.click("#cmpRun")
    # Simulate a reset arriving while the dialog owns focus.
    page.evaluate("document.getElementById('new').click()")
    expect(page.locator("#comparison")).not_to_be_visible()
    expect(page.locator("#cmpQuestion")).to_have_value("")
    assert counts() == saved
    # Pause the real first generation at entry and delete from a second client.
    from app.api.routes import compiler

    page.locator("#sessions button").first.click()
    expect(page.locator(".assistant .body")).to_be_visible()
    page.click("#compare")
    page.fill("#cmpQuestion", "What is my name?")
    ready, release = Event(), Event()
    original = compiler.counter.generate

    def pause(*args, **kwargs):
        ready.set()
        assert release.wait(20)
        return original(*args, **kwargs)

    with patch.object(compiler.counter, "generate", pause):
        with page.expect_response("**/ui/compare", timeout=180000) as deleted:
            page.click("#cmpRun")
            try:
                assert ready.wait(15)
                res = page.request.post(url + "/v2/memory/delete", data=page.evaluate("scope()"))
                assert res.ok
            finally:
                release.set()
        assert deleted.value.status == 409
        expect(page.locator("#cmpStatus")).to_contain_text("changed")
        assert not page.is_visible("#cmpPair")
    page.keyboard.press("Escape")
    page.click("#memory")
    page.click("#content .primary")
    expect(page.locator("#compare")).to_be_disabled()
    assert not errors, errors


if __name__ == "__main__":
    main(check_compare)
