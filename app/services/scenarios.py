"""Seeded paired histories. All positions are zero based until exported."""

import random
from dataclasses import dataclass

FAMILIES = ("location", "preference", "correction", "task", "competing", "unknown")
POSITIONS = ("early", "middle", "recent")
NAMES = "Aspen Birch Cedar Delta Elm Fern Grove Hazel Indigo Juniper Kestrel Linden Maple Nova Oak Pine Quartz Raven Sage Tulip".split()
FILLERS = (
    "Check the invoice for {client} in batch {n}.",
    "Did we archive the {client} notes for week {n}?",
    "Please proofread page {n} from {client}.",
    "Review {client} document {n} before lunch.",
    "Can you sort the {client} files from folder {n}?",
    "Show the delivery checklist for {client} order {n}.",
)


@dataclass(frozen=True)
class Scenario:
    key: str
    family: str
    position: str
    paraphrase: bool
    turns: int
    target: int
    fact: str
    question: str
    answer: str | None
    foil: str
    previous: str = ""
    stale: str = ""

    def dialogue(self):
        rng = random.Random(self.key + "/background")
        for i in range(self.turns):
            text = rng.choice(FILLERS).format(client=rng.choice(NAMES), n=rng.randrange(1000))
            if i == self.target:
                text = self.fact
            elif i == self.target - 1 and self.previous:
                text = self.previous
            elif i == self.target + 1:
                text = self.foil
            yield text, rng.choice(("Okay.", "Understood.", "Noted.", "Thanks for the details."))


def cases(turns=100, seed=2718):
    if turns < 20:
        raise ValueError("At least 20 turns required")
    for family in FAMILIES:
        for position in POSITIONS:
            for rep in range(8):
                key = f"{seed}/{family}/{position}/{rep}"
                rng = random.Random(key)
                project, other, value, decoy, old = rng.sample(NAMES, 5)
                project += str(rng.randint(10, 99))
                value += str(rng.randint(100, 999))
                decoy += str(rng.randint(100, 999))
                old += str(rng.randint(100, 999))
                target = {
                    "early": rng.randint(1, max(2, turns // 5)),
                    "middle": turns // 2 + rng.randint(-2, 2),
                    "recent": turns - rng.randint(2, 5),
                }[position]
                previous = stale = ""
                answer = value
                if family == "location":
                    fact = f"The {project} meeting room is {value}."
                    questions = (
                        f"Which meeting room is assigned to {project}?",
                        f"Where will {project} gather?",
                    )
                    foil = f"The {other} meeting room is {decoy}."
                elif family == "preference":
                    fact = f"I prefer the {value} layout for {project}."
                    questions = (
                        f"Which layout do I prefer for {project}?",
                        f"Name my favorite design for {project}.",
                    )
                    foil = f"I prefer the {decoy} layout for {other}."
                elif family == "correction":
                    previous = f"The {project} shipment code is {old}."
                    stale = old
                    fact = f"Correction: the {project} shipment code is now {value}."
                    questions = (
                        f"What is the current shipment code for {project}?",
                        f"Which reference should I use to track {project} now?",
                    )
                    foil = f"The {other} shipment code is {decoy}."
                elif family == "task":
                    fact = f"Task: submit the {value} report for {project}."
                    questions = (
                        f"Which report must I submit for {project}?",
                        f"Name the outstanding deliverable for {project}.",
                    )
                    foil = f"Task: submit the {decoy} report for {other}."
                elif family == "competing":
                    fact = f"We decided to use {value} for {project} hosting."
                    questions = (
                        f"What did we decide to use for {project} hosting?",
                        f"Who will run the servers for {project}?",
                    )
                    foil = f"We decided to use {decoy} for {project} analytics."
                else:
                    fact = f"The {project} meeting room is {value}."
                    questions = (
                        f"What is the {project} parking code?",
                        f"Which pass opens the garage for {project}?",
                    )
                    foil = f"The {other} parking code is {decoy}."
                    answer = None
                yield Scenario(
                    key,
                    family,
                    position,
                    bool(rep % 2),
                    turns,
                    target,
                    fact,
                    questions[rep % 2] + " Return only the identifier or UNKNOWN if missing.",
                    answer,
                    foil,
                    previous,
                    stale,
                )
