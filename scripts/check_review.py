"""Browser test with a temporary practice sheet."""

import tempfile
from pathlib import Path

from scripts.check_chat import main
from scripts.experiments import save
from scripts.review_answers import create


def check(page, url):
    errors = []
    page.on("request", lambda r: errors.append(1) if not r.url.startswith(url + "/") else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url + "/#practice")
    page.wait_for_selector("form:not([hidden])")
    assert "canary" not in page.inner_text("main")
    for width in (390, 1280):
        page.set_viewport_size(dict(width=width, height=810))
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    for k, v in dict(answerability="answerable", choice="tie", confidence="high").items():
        page.select_option("[name=" + k + "]", v)
    for k in ("facts", "reason"):
        page.fill("[name=" + k + "]", "Practice")
    page.click("button")
    page.wait_for_selector("text=All saved")
    assert not errors


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        save(root / "answers-manifest.json", dict(keys=["sample"]))
        save(
            root / "blind/sample.json",
            dict(
                query="What name?",
                history=["My name is Mina.", "OK"],
                A="Mina",
                B="Mina",
                reviewers=[],
                metadata="canary",
            ),
        )
        main(check, lambda _: create(root, "author", "test", "practice"))
