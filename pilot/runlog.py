"""Run log and code version, shared by the pilot scripts (moved out of refine.py on 2026-12-02 so that a script sent
to the GPU gate does not have to carry refine.py). Log(None) prints only (the gate keeps stdout as the run's log)."""

from __future__ import annotations

import time
from pathlib import Path


class Log:
    def __init__(self, path: Path | None):
        self.path = path
        self.t0 = time.time()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.handle = open(path, "a", encoding="utf-8")
        else:
            self.handle = None

    def __call__(self, *parts):
        line = time.strftime("%Y-%m-%d %H:%M:%S") + f" [{time.time() - self.t0:7.0f}s] " + " ".join(str(p) for p in parts)
        print(line, flush=True)
        if self.handle is not None:
            self.handle.write(line + "\n")
            self.handle.flush()


def code_version() -> str:
    path = Path(__file__).with_name("VERSION")
    return path.read_text().strip() if path.exists() else "unknown"
