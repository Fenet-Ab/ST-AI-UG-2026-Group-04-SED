"""Process-level peak RSS memory monitoring."""

import threading
import time

import psutil


class ProcessMemoryMonitor:
    """Sample the current process and its child processes' RSS memory."""

    def __init__(self, interval=0.05):
        self.interval = interval
        self.process = psutil.Process()
        self.peak_memory_bytes = 0
        self._stop_event = threading.Event()
        self._thread = None

    def _sample(self):
        try:
            processes = [self.process]
            processes.extend(self.process.children(recursive=True))

            total = 0
            for process in processes:
                try:
                    total += process.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue

            self.peak_memory_bytes = max(self.peak_memory_bytes, total)

        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    def _monitor(self):
        while not self._stop_event.is_set():
            self._sample()
            self._stop_event.wait(self.interval)

        self._sample()

    def start(self):
        self._sample()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._monitor,
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self):
        self._stop_event.set()

        if self._thread is not None:
            self._thread.join()

        return self.peak_memory_mb

    @property
    def peak_memory_mb(self):
        return round(self.peak_memory_bytes / (1024 * 1024), 4)
