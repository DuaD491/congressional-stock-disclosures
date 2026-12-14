import threading
import time
from typing import Optional


class RateLimiter:
    """Simple rate limiter enforcing a minimum interval between calls."""

    def __init__(self, requests_per_second: float = 1.0) -> None:
        self.min_interval = 1.0 / max(requests_per_second, 0.01)
        self._lock = threading.Lock()
        self._last_time: Optional[float] = None

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if self._last_time is None:
                self._last_time = now
                return
            elapsed = now - self._last_time
            sleep_for = self.min_interval - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)
            self._last_time = time.monotonic()
