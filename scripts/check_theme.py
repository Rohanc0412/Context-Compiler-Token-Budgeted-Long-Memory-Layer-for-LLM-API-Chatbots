"""Check local chat themes in Chrome using the disposable chat test database."""

from playwright.sync_api import expect

from scripts.check_chat import main


def check_theme(page, url):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(10000)
    page.emulate_media(color_scheme="light")
    page.goto(url, wait_until="networkidle")
    toggle = page.locator("#theme")

    def check(mode):
        dark = mode == "dark"
        expect(page.locator("html")).to_have_attribute("data-theme", mode)
        expect(page.locator("html")).to_have_css("color-scheme", mode)
        expect(toggle).to_have_accessible_name("Switch to light mode" if dark else "Switch to dark mode")
        expect(toggle.locator(".sun" if dark else ".moon")).to_be_visible()
        expect(toggle.locator("svg:visible")).to_have_count(1)
        expect(page.locator("html")).to_have_css(
            "background-color", "rgb(27, 27, 29)" if dark else "rgb(255, 255, 255)"
        )

    check("light")
    page.emulate_media(color_scheme="dark")
    check("dark")
    page.fill("#message", "Keep this draft")
    toggle.press("Enter")
    check("light")
    expect(page.locator("#message")).to_have_value("Keep this draft")
    page.reload(wait_until="networkidle")
    check("light")

    other = page.context.new_page()
    try:
        other.goto(url, wait_until="networkidle")
        toggle.click()
        expect(other.locator("html")).to_have_attribute("data-theme", "dark")
        other.locator("#theme").click()
        check("light")
    finally:
        other.close()

    page.fill("#message", "My meeting is scheduled for Tuesday at 10 AM.")
    page.click("#send")
    expect(page.locator(".assistant .body")).to_be_visible(timeout=90000)
    expect(page.locator("#composer")).to_have_attribute("aria-busy", "false")
    for width in (1440, 390, 320):
        page.set_viewport_size({"width": width, "height": 810})
        for mode in ("dark", "light"):
            # Sample in the click task. A retrying assertion would miss a one-frame color mismatch.
            colors = toggle.evaluate(
                """button => {
                  button.click();
                  const bubble = getComputedStyle(document.querySelector(".turn.user"));
                  return [bubble.color, bubble.backgroundColor];
                }"""
            )
            assert colors == (
                ["rgb(244, 244, 244)", "rgb(50, 50, 54)"]
                if mode == "dark"
                else ["rgb(21, 21, 21)", "rgb(235, 235, 234)"]
            ), (width, mode, colors)
            check(mode)
            assert page.eval_on_selector(".bar", "bar => bar.scrollWidth <= bar.clientWidth")
            page.click("#compare")
            expect(page.locator("#cmpRun")).to_be_enabled()
            expect(page.locator("#comparison")).to_have_css("color-scheme", mode)
            assert page.eval_on_selector(
                "#cmpQuestion",
                """field => getComputedStyle(field, "::placeholder").color ===
                     getComputedStyle(document.querySelector("#comparison small")).color""",
            )
            page.click("#cmpClose")

    page.add_init_script(
        """Object.defineProperty(window, 'localStorage', {get() { throw new Error('Storage blocked'); }});"""
    )
    page.reload(wait_until="networkidle")
    check("dark")
    toggle.click()
    check("light")
    assert not errors, errors


if __name__ == "__main__":
    main(check_theme)
