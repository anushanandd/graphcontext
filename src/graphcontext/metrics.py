from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any


class MetricsRecorder:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._counts: dict[str, int] = {}

    def emit(self, event: str, **fields: Any) -> None:
        record = {"timestamp": time.time(), "event": event, **fields}
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":"))
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(encoded)
                handle.write("\n")
            self._counts[event] = self._counts.get(event, 0) + 1

    def counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)
