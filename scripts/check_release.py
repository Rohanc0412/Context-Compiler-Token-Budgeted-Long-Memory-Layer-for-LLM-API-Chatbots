"""Build a source-only local portfolio archive from an explicit file selection."""

import argparse
import gzip
import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.experiments import BASE, ROOT

TOP = set(
    "README.md LICENSE .gitignore .gitattributes .dockerignore .env.example docker-compose.yml compose.smoke.yml Dockerfile alembic.ini ruff.toml Run-LocalChat.cmd requirements.txt requirements-chat.txt requirements-encoder.txt requirements-ml.txt demo.sh".split()
)
DOCS = set(
    """architecture.md failure-gallery.md local-release.md compare.png chat-reply.png chat.png decisions.md demo.png evaluation.md fictional-controls.json inspector.html local-comparison.html local-comparison.json local-study.md pilot-prompts.json paired-results.json paired-rows.jsonl.gz real-conversations.md real-results.json scale-results.json scale.json.gz study-results.json study.json.gz study.png portfolio.html walkthrough.mp4 walkthrough.vtt walkthrough.md""".split()
)
SAFE = {".py", ".js", ".cjs", ".svg", ".html", ".css", ".sh", ".gitkeep", ".yml"}
SENSITIVE = re.compile(
    r"(?i)(?:[a-z]:[\\/]users[\\/]|/home/[\w.-]+/|-----BEGIN [A-Z ]*PRIVATE KEY|sk-[a-z0-9_-]{30,}|gh[pousr]_[a-z0-9]{25,}|(?:API_KEY|ACCESS_TOKEN)\s*=\s*['\"][a-z0-9_-]{20,})"
)


def validate(name, data):
    if name.endswith((".mp4", ".png")):
        return
    if name.endswith(".gz"):
        data = gzip.decompress(data)
    text = data.decode("utf8")
    if SENSITIVE.search(text):
        raise ValueError("Review sensitive content in " + name)
    if name.startswith("docs/studies/") and re.search(
        r'"(history|prompt|query|user_id|session_id|reviewer|reason|answer)"\s*:', text
    ):
        raise ValueError("Raw trial data in " + name)


def selected():
    for file in sorted(TOP):
        yield ROOT / file
    for file in sorted(DOCS):
        yield ROOT / "docs" / file
    for name in ("app", "scripts", "tests", ".github/workflows"):
        for f in sorted((ROOT / name).rglob("*")):
            if f.is_file() and f.suffix in SAFE and "__pycache__" not in f.parts:
                yield f
    for path in (
        "v2/corpus.json",
        "v2/protocol.md",
        "v2/protocol.json",
        "v2/historical-r2.json",
        "frozen-v1/audit.json",
        "frozen-v2/results.json",
        "local-load-v2/load.json",
        "v2/verification.json",
    ):
        yield ROOT / "docs/studies" / path
    for pattern in ("v2/development-*.json", "v2/pilot-*.json"):
        yield from sorted((ROOT / "docs/studies").glob(pattern))


def links(folder):
    for path in [
        folder / "README.md",
        *list((folder / "docs").rglob("*.md")),
        folder / "docs/portfolio.html",
    ]:
        raw = path.read_text(encoding="utf8")
        for url in re.findall(r'(?:\]\(|(?:src|href)=")([^)"\s]+)', raw):
            url = url.split("#")[0]
            if not url or url.startswith(("https://", "http://")):
                continue
            resolved = (path.parent / url).resolve()
            if not resolved.is_relative_to(folder.resolve()) or not resolved.exists():
                raise ValueError(f"Broken local link in {path.name}: {url}")


def package():
    root = BASE / "release"
    root.mkdir(parents=True, exist_ok=True)
    output = root / "ContextCompiler-local.zip"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        target = Path(tmp) / "bundle.zip"
        with ZipFile(target, "w", ZIP_DEFLATED) as z:
            for path in selected():
                if path.is_symlink() or not path.resolve().is_relative_to(ROOT.resolve()):
                    raise ValueError("Unsafe path")
                name = path.relative_to(ROOT).as_posix()
                data = path.read_bytes()
                validate(name, data)
                z.writestr(name, data)
        with ZipFile(target) as z:
            assert z.testzip() is None
            folder = Path(tmp) / "clean"
            z.extractall(folder)
            links(folder)
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    "import sys,os;sys.path.insert(0,os.getcwd());import pytest;sys.exit(pytest.main(['-q','--tb=short']))",
                ],
                cwd=folder,
                check=True,
            )
            print("Verified files", len(z.namelist()))
        target.replace(output)
    print(output.name, hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--offline", action="store_true", required=True)
    p.parse_args()
    package()
