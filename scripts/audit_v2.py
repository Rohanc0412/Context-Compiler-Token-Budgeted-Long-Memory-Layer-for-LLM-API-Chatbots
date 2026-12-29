"""Diagnostic only. Recompile the 100 historical v1 questions without reusing replies."""

from scripts.experiments import fixture, read, run_dir, startup
from scripts.study_files import destination, publish


def main():
    cc, _ = startup()
    from app.services.comparison import trial

    root = run_dir("frozen-v1")
    data = {}
    for key in read(root / "answers-manifest.json")["keys"]:
        sample = read(root / "blind" / (key + ".json"))
        history = sample["history"]
        with fixture(key, history) as (_, snap):
            for method in ("recent", "adaptive", "adaptive_v2"):
                r = trial(cc, snap, sample["query"], method, 512, output=96, generate=False)
                d = data.setdefault(method, dict(n=0, missing=0, whole=0, input=0))
                d["n"] += 1
                last = [s for s in r["source"] if s["position"] == len(history)]
                d["missing"] += not last
                d["whole"] += any(s["text"] == history[-1] for s in last)
                d["input"] += r["input"]
    print(data)
    publish(destination("v2"), {"historical-r2.json": data})


if __name__ == "__main__":
    main()
