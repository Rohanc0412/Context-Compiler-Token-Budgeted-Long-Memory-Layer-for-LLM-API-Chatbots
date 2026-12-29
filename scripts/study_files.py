"""Safe destinations for aggregate study outputs."""

import json
from pathlib import Path

from scripts.experiments import ROOT, run_dir


def destination(name, out=None):
    run_dir(name)
    base = (ROOT / "docs" / "studies").resolve()
    path = Path(out or base / name).resolve()
    if path == base or not path.is_relative_to(base):
        raise ValueError("Choose a new directory under docs/studies")
    return path


def publish(folder, files):
    folder.mkdir(parents=True, exist_ok=True)
    pending = {}
    for name, value in files.items():
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError("Invalid output name")
        path = folder / name
        raw = (
            value
            if isinstance(value, str)
            else json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        ).encode()
        if path.is_symlink() or (path.exists() and path.read_bytes() != raw):
            raise FileExistsError(f"Refusing to replace {name}. Choose a new output directory.")
        if not path.exists():
            pending[path] = raw
    for path, raw in pending.items():
        with path.open("xb") as f:
            f.write(raw)
