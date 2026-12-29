"""Build a self-contained inspector of paired benchmark examples."""

import argparse
import json
import subprocess
import sys
import uuid
from pathlib import Path

from scripts.paired import offline, tokenizer


def build(backend="python"):
    offline()
    from app.services.paired_eval import run
    from app.services.scenarios import cases

    def pick(case):
        return case.key.split("/")[-1] in ("0", "1")

    data = {"cases": {c.key: vars(c) for c in cases() if pick(c)}, "runs": {}}
    for key, case in data["cases"].items():
        scenario = next(c for c in cases() if c.key == key)
        case["history"] = [
            dict(
                turn=i + 1,
                role=role,
                text=msg,
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{key}/100/{2 * i + j}")),
            )
            for i, turn in enumerate(scenario.dialogue())
            for j, (role, msg) in enumerate(zip(("user", "assistant"), turn))
        ]
    output = subprocess.check_output([sys.executable, "-m", "scripts.demo"], text=True)
    data["demo"] = json.loads(output)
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
