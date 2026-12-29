"""Local task intents and conservative matching against the open task list."""

import re

_DONE = re.compile(
    r"(?:i(?: have|'ve)? (?:completed|finished)|done:|completed(?: task)?:|task completed:)\s+([^?.!;\n]+)[.!]?",
    re.I,
)
_TASK_LIST = re.compile(
    r"(?:(?:what|which)(?: are)?(?: my)?(?: open| pending| remaining| outstanding)? tasks"
    r"(?: (?:are |do i have )?(?:still )?(?:open|pending|remaining|left|outstanding|to do))?"
    r"|(?:list|show)(?: me)?(?: all)?(?: my)?(?: open| pending| remaining| outstanding)? tasks"
    r"|what(?: is|'s) (?:still )?(?:pending|left on my (?:todo|to-do) list))\s*[?!.]*",
    re.I,
)


def completion(text):
    match = _DONE.fullmatch(text.strip().replace("’", "'"))
    if match and not re.search(r"\b(?:but|and|except|if|maybe|not|almost)\b", match[1], re.I):
        return match[1].strip().casefold()
    return None


def match_task(tasks, target):
    # Never match fragments such as "report" to "report A".
    def normalize(text):
        return re.sub(r"^(?:(?:complete|finish) )?(?:the |an? )?", "", " ".join(text.casefold().split()))

    exact = [t for t in tasks if t.subject == target]
    matches = exact or [t for t in tasks if normalize(t.subject or "") == normalize(target)]
    return matches[0] if len(matches) == 1 else None


def task_intent(text):
    if _TASK_LIST.fullmatch(text.strip()):
        return "pending"
    if completion(text):
        return "completion"
    parts = [s.strip() for s in re.split(r"[.;\n]", text) if s.strip()]
    if parts and all(re.fullmatch(r"(?:task|todo):\s*[^?]{3,120}", s, re.I) for s in parts):
        return "tasks_added"
    return None


def task_reply(intent, message, memories, included):
    tasks = [m for m in memories if m.type == "task"]
    selected = [t for t in tasks if str(t.memory_id) in included["memory_ids"]]
    if intent == "completion":
        task = match_task(tasks, completion(message))
        if task is None:
            return "I couldn't match that to a single open task. Use the full task name."
        if task not in selected:
            return "Thanks for the update."
        return "Marked as done: " + task.value_json["text"] + "."
    if intent == "tasks_added":
        return "Got it. I'll keep track of your tasks in this chat."
    if not tasks:
        return "There are no open tasks in this chat."
    lines = ["Open tasks"] + ["- " + t.value_json["text"] for t in selected]
    if len(selected) < len(tasks):
        lines.append("Some tasks didn't fit. Increase the input budget to see more.")
    return "\n".join(lines)
