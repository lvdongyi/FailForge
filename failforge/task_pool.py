"""task_pool.py — flock-based dynamic task claiming over NFS pool.jsonl.

API:
    init_pool_paths(pool_dir)
    claim_one(host, dataset) -> dict | None
        Atomically pick one pending row matching dataset; mark claimed.
        Returns row dict (with 'instance' and 'dataset' keys) or None if pool empty.
    mark_done_one(instance_id, exit_code, host)
        Atomically mark the most recent claimed row for (host, instance_id) as done/failed.

Concurrency model:
    - Single fcntl.flock(LOCK_EX) on pool_dir/pool.lock around every read+write of pool.jsonl
    - Per-call cost ~ O(N) lines; for N=16k this is ~5ms — fine since claims are not in hot path.
    - Multiple processes on multiple hosts contend for the lock safely (NFS v4 advisory locks).

Pool record schema:
    {id, dataset, instance, status: pending|claimed|done|failed,
     host, claimed_at, done_at, exit_code, attempts, batch_id?}
"""
import os
import json
import time
import fcntl
from typing import Optional


_POOL_DIR = os.environ.get("FAILFORGE_POOL_DIR", "./runs/_task_pool")
_POOL_FILE = os.path.join(_POOL_DIR, "pool.jsonl")
_LOCK_FILE = os.path.join(_POOL_DIR, "pool.lock")


def init_pool_paths(pool_dir: str):
    """Override pool dir if needed (testing or alternate pools)."""
    global _POOL_DIR, _POOL_FILE, _LOCK_FILE
    _POOL_DIR = pool_dir
    _POOL_FILE = os.path.join(pool_dir, "pool.jsonl")
    _LOCK_FILE = os.path.join(pool_dir, "pool.lock")


def _load_rows():
    for attempt in range(5):
        try:
            rows = []
            with open(_POOL_FILE) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            rows.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
            return rows
        except OSError as e:
            if e.errno == 116 and attempt < 4:  # Stale file handle — NFS rename race
                time.sleep(0.5)
                continue
            raise
    return []


def _save_rows(rows):
    tmp = _POOL_FILE + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for _retry in range(5):
        try:
            os.rename(tmp, _POOL_FILE)
            return
        except (FileNotFoundError, OSError):
            time.sleep(0.5 + _retry * 0.5)
            if not os.path.exists(tmp):
                with open(tmp, "w") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
    os.rename(tmp, _POOL_FILE)


def _with_lock(fn):
    for attempt in range(5):
        lockf = open(_LOCK_FILE, "w")
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        try:
            return fn()
        except OSError as e:
            if e.errno == 116 and attempt < 4:  # Stale file handle
                time.sleep(1)
                continue
            raise
        finally:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)
            lockf.close()


def claim_one(host: str, dataset: Optional[str] = None) -> Optional[dict]:
    """Pick one pending row, mark claimed. Returns row dict or None.

    If dataset is None, pick any pending. If dataset is set, only pick that dataset.
    """
    def _do():
        rows = _load_rows()
        # Pass 1: prefer tasks previously assigned to this worker (affinity)
        for r in rows:
            if r["status"] != "pending":
                continue
            if dataset is not None and r["dataset"] != dataset:
                continue
            if r.get("host") != host:
                continue
            r["status"] = "claimed"
            r["host"] = host
            r["claimed_at"] = time.time()
            r["attempts"] += 1
            _save_rows(rows)
            return dict(r)
        # Pass 2: any pending task
        for r in rows:
            if r["status"] != "pending":
                continue
            if dataset is not None and r["dataset"] != dataset:
                continue
            r["status"] = "claimed"
            r["host"] = host
            r["claimed_at"] = time.time()
            r["attempts"] += 1
            _save_rows(rows)
            return dict(r)
        return None
    return _with_lock(_do)


def mark_done_one(instance_id: str, exit_code: int, host: str):
    """Mark the (claimed by host) row for instance_id as done|failed."""
    def _do():
        rows = _load_rows()
        new_status = "done" if exit_code == 0 else "failed"
        now = time.time()
        # Find the most recent claimed row for this (host, instance) pair.
        target = None
        for r in rows:
            if r["instance"] == instance_id and r["status"] == "claimed" and r["host"] == host:
                if target is None or (r.get("claimed_at") or 0) > (target.get("claimed_at") or 0):
                    target = r
        if target is None:
            # Fallback: any claimed row for instance_id (e.g. host mismatch from a stale claim)
            for r in rows:
                if r["instance"] == instance_id and r["status"] == "claimed":
                    target = r
                    break
        if target is None:
            return False
        target["status"] = new_status
        target["done_at"] = now
        target["exit_code"] = exit_code
        _save_rows(rows)
        return True
    return _with_lock(_do)


def pool_summary() -> dict:
    """Return {pending, claimed, done, failed} counts. Retries on NFS transient errors."""
    counts = {"pending": 0, "claimed": 0, "done": 0, "failed": 0}
    for _retry in range(3):
        try:
            rows = _load_rows()
            break
        except (FileNotFoundError, OSError):
            if _retry < 2:
                import time as _time
                _time.sleep(0.5 + _retry)
                continue
            return counts
    for r in rows:
        s = r.get("status", "pending")
        counts[s] = counts.get(s, 0) + 1
    return counts


def sample_pending(n: int = 5, dataset: Optional[str] = None) -> list:
    """Return up to n random pending rows (read-only, no lock)."""
    import random as _random
    try:
        rows = _load_rows()
    except FileNotFoundError:
        return []
    pending = [r for r in rows if r.get("status") == "pending"
               and (dataset is None or r.get("dataset") == dataset)]
    return _random.sample(pending, min(n, len(pending)))


def add_tasks(new_rows: list, dedup=True):
    """Add new task rows to pool. Each row needs at minimum: {dataset, instance}.
    Deduplicates by (dataset, instance) if dedup=True — skips rows already in pool
    with status pending or claimed.
    Returns count of actually added rows.
    """
    def _do():
        rows = _load_rows()
        existing = set()
        if dedup:
            for r in rows:
                existing.add((r.get("dataset"), r["instance"]))
        max_id = max((r.get("id", 0) for r in rows), default=0)
        added = 0
        for nr in new_rows:
            key = (nr.get("dataset"), nr["instance"])
            if dedup and key in existing:
                continue
            max_id += 1
            row = {
                "id": max_id,
                "dataset": nr.get("dataset", "0326"),
                "instance": nr["instance"],
                "status": "pending",
                "attempts": nr.get("attempts", 0),
            }
            rows.append(row)
            existing.add(key)
            added += 1
        if added > 0:
            _save_rows(rows)
        return added
    return _with_lock(_do)


def claim_batch(host: str, count: int = 5, dataset: Optional[str] = None) -> list:
    """Pick up to `count` pending rows, mark all claimed. Returns list of row dicts (may be shorter than count or empty)."""
    def _do():
        rows = _load_rows()
        claimed = []
        now = time.time()
        # Pass 1: prefer tasks previously assigned to this worker (affinity)
        for r in rows:
            if len(claimed) >= count:
                break
            if r["status"] != "pending":
                continue
            if dataset is not None and r["dataset"] != dataset:
                continue
            if r.get("host") != host:
                continue
            r["status"] = "claimed"
            r["host"] = host
            r["claimed_at"] = now
            r["attempts"] += 1
            claimed.append(dict(r))
        # Pass 2: any pending task
        for r in rows:
            if len(claimed) >= count:
                break
            if r["status"] != "pending":
                continue
            if dataset is not None and r["dataset"] != dataset:
                continue
            if r.get("id") in {c["id"] for c in claimed}:
                continue
            r["status"] = "claimed"
            r["host"] = host
            r["claimed_at"] = now
            r["attempts"] += 1
            claimed.append(dict(r))
        if claimed:
            _save_rows(rows)
        return claimed
    return _with_lock(_do)
