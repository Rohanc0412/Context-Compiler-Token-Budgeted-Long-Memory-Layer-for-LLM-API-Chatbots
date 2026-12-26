"""Build a self-contained inspector of paired benchmark examples."""

import argparse
import json
from pathlib import Path

from scripts.paired import offline, tokenizer


def build(backend="python"):
    offline()
    from app.services.paired_eval import run
    from app.services.scenarios import cases

    def pick(case):
        return case.key.split("/")[-1] in ("0", "1")

    data = {"cases": {c.key: vars(c) for c in cases() if pick(c)}, "runs": {}}
    with tokenizer(backend) as counter:
        for row in run(counter, lengths=[100], inspect=True, select=pick):
            data["runs"].setdefault(row["budget"], {}).setdefault(row["case"], {})[row["method"]] = row
    html = Path(__file__).with_name("inspector.html").read_text(encoding="utf-8")
    return html.replace("FIXTURE_DATA", json.dumps(data).replace("<", r"\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=["python", "node"], default="python")
    Path("docs").mkdir(exist_ok=True)
    Path("docs/inspector.html").write_text(build(parser.parse_args().encoder), encoding="utf-8")
