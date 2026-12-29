"""Fictional, prelabelled controls for error analysis. Never mixed into the public-corpus metrics."""

from collections import defaultdict
from statistics import fmean

from app.services.answer_eval import matches, score
from scripts.experiments import ROOT, event_id, fixture, save, source_hash, startup


def controls():
    # Source indices refer to user turns, zero-based across all messages.
    return [
        (
            "distant",
            ["The launch codename is Periwinkle.", "Understood."]
            + [
                msg
                for n in range(12)
                for msg in (
                    f"Discuss workshop invoice {n} and the receipts.",
                    f"Invoice {n} includes supplies, name tags, printing and travel.",
                )
            ],
            "What was the launch codename? Give just the name.",
            [(0, ["Periwinkle"])],
            [],
            False,
        ),
        (
            "correction",
            [
                "My design review is scheduled for Friday at 3 PM in Bristol.",
                "Friday in Bristol.",
                "My design review has been rescheduled to Tuesday at 11 AM in York.",
                "Understood.",
            ],
            "When and where is my design review?",
            [(2, ["Tuesday"]), (2, ["11 AM", "11:00"]), (2, ["York"])],
            ["Friday", "3 PM", "Bristol"],
            False,
        ),
        (
            "owner",
            ["Mira owns the Atlas project. Omar owns the Drift project.", "Understood."],
            "Who owns the Atlas project? Give just a name.",
            [(0, ["Mira"])],
            ["Omar"],
            False,
        ),
        (
            "units",
            ["The cobalt box weighs 16 kilograms. The red box weighs 21 kilograms.", "Understood."],
            "How much does the cobalt box weigh?",
            [(0, ["16 kg", "16 kilograms"])],
            ["21 kg", "21 kilograms"],
            False,
        ),
        (
            "unknown",
            ["The gallery has a blue front door.", "Understood."],
            "Based only on what I told you, what is the gallery's street address? Say unknown if I didn't give it.",
            [],
            [],
            True,
        ),
        (
            "distractor",
            [
                "We picked Elm for the studio. We picked Birch for the library.",
                "Understood.",
                "We picked Pine for the gym.",
                "Understood.",
            ],
            "What did we pick for the library? Give just the word.",
            [(0, ["Birch"])],
            ["Pine", "Elm"],
            False,
        ),
    ]


def run():
    cc, _ = startup()
    from app.services.comparison import compare

    report = []
    scores = defaultdict(list)
    for i, (name, history, query, required, forbidden, unknown) in enumerate(controls()):
        label = dict(
            required=[dict(sources=[str(event_id(name, j))], aliases=aliases) for j, aliases in required],
            superseded=forbidden if name == "correction" else [],
            forbidden=forbidden,
            unknown=unknown,
        )
        with fixture(name, history) as (_, snap):
            pair = compare(cc, snap, query, 256, output=64, reverse=bool(i % 2))
            if not i:
                verify = compare(cc, snap, query, 256, output=64, reverse=True)
                for a, b in zip(pair["trials"], verify["trials"]):
                    for key in ["source", "prompt", "input", "output", "answer"]:
                        assert a[key] == b[key], f"Order changed {key}"
        for row in pair["trials"]:
            result = score(row["answer"], label, row["source"])
            passed = row["status"] == "ok" and result["rubric_pass"]
            scores[row["strategy"]].append(passed)
            stale = any(matches(s["text"], [term]) for s in row["source"] for term in label["superseded"])
            report.append(
                dict(
                    case=name,
                    method=row["strategy"],
                    query=query,
                    answer=row["answer"],
                    tokens=row.get("input"),
                    passed=passed,
                    stale_in_prompt=stale,
                    **result,
                )
            )
            print(
                name,
                row["strategy"],
                passed,
                row["answer"][:150] if row["answer"] else row["status"],
                flush=True,
            )
    save(
        ROOT / "docs" / "fictional-controls.json",
        dict(
            controls=report,
            source=source_hash(),
            budget=256,
            output=64,
            seed=2718,
            mode="model-only",
            phrase_pass_rate={k: fmean(v) for k, v in scores.items()},
        ),
    )


if __name__ == "__main__":
    run()
