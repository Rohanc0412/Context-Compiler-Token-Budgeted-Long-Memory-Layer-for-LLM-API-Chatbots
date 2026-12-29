"""Disposable walkthrough. Never opens the saved personal chat database."""

import argparse
import tempfile
import webbrowser
from pathlib import Path

from scripts.doctor import check
from scripts.local_instance import instance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--open", action="store_true")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        check(0, folder=folder)
        (folder / ".isolated").touch()
        with instance(folder) as (client, _, ms):
            for role, text in [
                ("user", "My name is Mira. My project is RiverMap."),
                ("assistant", "Thanks, Mira."),
            ]:
                client.post(
                    "/events", json=dict(user_id="local", session_id="walkthrough", role=role, text=text)
                ).raise_for_status()
            print("Fictional demo ready", client.base_url, round(ms), "ms", flush=True)
            if args.open:
                webbrowser.open(str(client.base_url))
            try:
                input("Press Enter to stop the disposable demo. ")
            except (KeyboardInterrupt, EOFError):
                pass


if __name__ == "__main__":
    main()
