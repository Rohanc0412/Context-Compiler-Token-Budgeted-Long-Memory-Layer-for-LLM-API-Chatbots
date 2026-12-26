import re

EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<!\w)\+?(?:\d[\s().-]*){8,14}\d(?!\w)")


def redact(text: str) -> str:
    return PHONE_RE.sub("[redacted-phone]", EMAIL_RE.sub("[redacted-email]", text))
