"""Frozen v2 holdout. The original paired fixtures remain a separate experiment."""

import re
from dataclasses import dataclass

from app.services.scenarios import Scenario, cases

SEED = 7309
VERSION = "office-v2"
REVISION = "e9b6763023c676ca8431644204f50c2b100d9aab"


@dataclass(frozen=True)
class HeldOut(Scenario):
    def dialogue(self):
        for i, (text, response) in enumerate(super().dialogue()):
            if i not in (self.target, self.target + 1, self.target - 1):
                # A recurring archive of twenty batches per client supplies near duplicates.
                text = re.sub(r"\d+", lambda m: str(int(m.group()) % 20), text)
            if self.family == "correction" and i == self.target - 2:
                text = self.previous.replace(self.stale, "First901")
            if i == self.turns // 2 and abs(i - self.target) > 2:
                text = "Task: prepare the unrelated budget review."
            yield text, response


def holdout(length):
    for case in cases(length, SEED):
        yield HeldOut(**vars(case))
