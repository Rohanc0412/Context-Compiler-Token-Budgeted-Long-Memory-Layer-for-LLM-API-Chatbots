"""Optional headless browser check against the generated local report."""

from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1250, "height": 720})
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.goto(Path("docs/inspector.html").resolve().as_uri())
        assert page.locator("#scenario option").count() == 36
        assert page.locator("#cards article").count() == 2
        page.locator("#cards .links a").first.click()
        assert page.locator("#log p:target").count() == 1
        page.locator("#transcript summary").click()
        for budget in ("128", "256", "512"):
            page.select_option("#budget", budget)
            for method in ("structured", "lexical", "combined"):
                page.select_option("#method", method)
                assert page.locator("#cards meter").nth(1).get_attribute("max") == budget
        page.locator("#replay").click()
        assert "Room absent" in page.locator("#demo").inner_text()
        page.screenshot(path="docs/demo.png", full_page=True)
        for width in (390, 768, 1250):
            page.set_viewport_size({"width": width, "height": 800})
            for button in ("compare", "replay"):
                page.locator("#" + button).click()
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
