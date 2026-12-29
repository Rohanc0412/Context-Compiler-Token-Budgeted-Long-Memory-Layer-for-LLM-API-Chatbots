"""Explicit downloads for the local chat model or the offline dataset benchmark."""

import argparse
import hashlib
from pathlib import Path

import httpx

CACHE = Path(__file__).resolve().parents[1] / ".local"
MODEL = CACHE / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
TREES = CACHE / "2023-04-12_oasst_ready.trees.jsonl.gz"
OASST = "fdf72ae0827c1cda404aff25b6603abec9e3399b"
WILD = "f12f35c1a0a6084770f68fa40a6167d36b1984e1"
QWEN = "91cad51170dc346986eccefdc2dd33a9da36ead9"


def download(path, repo, revision, sha):
    CACHE.mkdir(exist_ok=True)
    if path.exists():
        with path.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() == sha:
                return
        raise ValueError(f"Unexpected contents in {path.name}")
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{path.name}"
    tmp = path.with_suffix(".part")
    digest = hashlib.sha256()
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=90) as response:
            response.raise_for_status()
            with tmp.open("wb") as out:
                for block in response.iter_bytes(1024 * 1024):
                    out.write(block)
                    digest.update(block)
        if digest.hexdigest() != sha:
            raise ValueError("Downloaded file failed SHA-256 verification")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("asset", choices=["model", "datasets"])
    args = parser.parse_args()
    if args.asset == "model":
        download(
            MODEL,
            "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            QWEN,
            "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
        )
    else:
        download(
            TREES,
            "datasets/OpenAssistant/oasst1",
            OASST,
            "2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7",
        )
        from scripts.real_conversations import fetch_samples

        fetch_samples()


if __name__ == "__main__":
    main()
