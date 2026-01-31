"""Latency tracking for evaluation."""

import time
import json
import csv
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field, asdict
from statistics import mean, stdev, median
from loguru import logger


@dataclass
class LatencyRecord:
    """Single latency measurement."""
    operation: str
    duration_ms: float
    timestamp: float
    metadata: dict = field(default_factory=dict)


@dataclass
class LatencyStats:
    """Statistics for a set of latency measurements."""
    operation: str
    count: int
    mean_ms: float
    median_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    p95_ms: float
    p99_ms: float


class LatencyTracker:
    """
    Track and analyze latencies for operations.

    Usage:
        tracker = LatencyTracker()

        with tracker.track("retrieval"):
            # do retrieval

        tracker.report()
    """

    def __init__(self):
        self.records: list[LatencyRecord] = []
        self._current_op: Optional[str] = None
        self._start_time: Optional[float] = None

    def track(self, operation: str, metadata: dict = None):
        """Context manager for tracking an operation."""
        return _LatencyContext(self, operation, metadata or {})

    def start(self, operation: str):
        """Start tracking an operation."""
        self._current_op = operation
        self._start_time = time.perf_counter()

    def stop(self, metadata: dict = None) -> float:
        """Stop tracking and record latency. Returns duration in ms."""
        if self._start_time is None:
            return 0.0

        duration = (time.perf_counter() - self._start_time) * 1000  # to ms

        self.records.append(LatencyRecord(
            operation=self._current_op or "unknown",
            duration_ms=duration,
            timestamp=time.time(),
            metadata=metadata or {},
        ))

        self._current_op = None
        self._start_time = None

        return duration

    def record(self, operation: str, duration_ms: float, metadata: dict = None):
        """Directly record a latency measurement."""
        self.records.append(LatencyRecord(
            operation=operation,
            duration_ms=duration_ms,
            timestamp=time.time(),
            metadata=metadata or {},
        ))

    def get_stats(self, operation: Optional[str] = None) -> dict[str, LatencyStats]:
        """Get latency statistics, optionally filtered by operation."""
        # Group by operation
        by_op: dict[str, list[float]] = {}

        for record in self.records:
            if operation and record.operation != operation:
                continue

            if record.operation not in by_op:
                by_op[record.operation] = []
            by_op[record.operation].append(record.duration_ms)

        # Compute stats
        stats = {}
        for op, durations in by_op.items():
            if not durations:
                continue

            sorted_d = sorted(durations)
            n = len(sorted_d)

            stats[op] = LatencyStats(
                operation=op,
                count=n,
                mean_ms=mean(durations),
                median_ms=median(durations),
                std_ms=stdev(durations) if n > 1 else 0.0,
                min_ms=min(durations),
                max_ms=max(durations),
                p95_ms=sorted_d[int(n * 0.95)] if n > 1 else sorted_d[-1],
                p99_ms=sorted_d[int(n * 0.99)] if n > 1 else sorted_d[-1],
            )

        return stats

    def report(self) -> str:
        """Generate a text report of latencies."""
        stats = self.get_stats()

        lines = ["Latency Report", "=" * 60]

        for op, s in stats.items():
            lines.append(f"\n{op}:")
            lines.append(f"  Count:  {s.count}")
            lines.append(f"  Mean:   {s.mean_ms:.2f} ms")
            lines.append(f"  Median: {s.median_ms:.2f} ms")
            lines.append(f"  Std:    {s.std_ms:.2f} ms")
            lines.append(f"  Min:    {s.min_ms:.2f} ms")
            lines.append(f"  Max:    {s.max_ms:.2f} ms")
            lines.append(f"  P95:    {s.p95_ms:.2f} ms")
            lines.append(f"  P99:    {s.p99_ms:.2f} ms")

        return '\n'.join(lines)

    def save_csv(self, path: Path):
        """Save latency records to CSV."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['operation', 'duration_ms', 'timestamp', 'metadata'])

            for record in self.records:
                writer.writerow([
                    record.operation,
                    record.duration_ms,
                    record.timestamp,
                    json.dumps(record.metadata),
                ])

        logger.debug(f"Saved {len(self.records)} latency records to {path}")

    def save_stats_csv(self, path: Path):
        """Save latency statistics to CSV."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        stats = self.get_stats()

        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'operation', 'count', 'mean_ms', 'median_ms', 'std_ms',
                'min_ms', 'max_ms', 'p95_ms', 'p99_ms'
            ])

            for s in stats.values():
                writer.writerow([
                    s.operation, s.count, s.mean_ms, s.median_ms, s.std_ms,
                    s.min_ms, s.max_ms, s.p95_ms, s.p99_ms
                ])

        logger.debug(f"Saved latency stats to {path}")

    def clear(self):
        """Clear all records."""
        self.records = []


class _LatencyContext:
    """Context manager for latency tracking."""

    def __init__(self, tracker: LatencyTracker, operation: str, metadata: dict):
        self.tracker = tracker
        self.operation = operation
        self.metadata = metadata

    def __enter__(self):
        self.tracker.start(self.operation)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.tracker.stop(self.metadata)
        return False


# Global tracker for convenience
_global_tracker = LatencyTracker()


def get_global_tracker() -> LatencyTracker:
    """Get the global latency tracker."""
    return _global_tracker


def track_latency(operation: str, metadata: dict = None):
    """Track latency using the global tracker."""
    return _global_tracker.track(operation, metadata)
