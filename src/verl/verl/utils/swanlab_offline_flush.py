# Copyright 2024 Bytedance Ltd. and/or its affiliates
"""Throttled disk flush for SwanLab offline runs.

SwanLab 0.10 ``DataStoreWriter.write`` intentionally skips flush (NAS / high-freq
IO). Offline stores stay 0 bytes until ``finish()``, so a login-node cron cannot
sync mid-run. This module monkeypatches ``write`` to call ``ensure_flushed`` at
most once per interval. Install from Tracking when ``SWANLAB_MODE=offline``.

Env:
  SWANLAB_OFFLINE_FLUSH=0          disable
  SWANLAB_OFFLINE_FLUSH_INTERVAL_S  default 2.0
"""

from __future__ import annotations

import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

_installed = False
_lock = threading.Lock()
_last_flush_mono = 0.0


def install_offline_flush(interval_s: float | None = None) -> bool:
    """Patch ``DataStoreWriter.write`` once. Returns True if patch is active."""
    global _installed, _last_flush_mono
    if _installed:
        return True
    flag = os.environ.get("SWANLAB_OFFLINE_FLUSH", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    if interval_s is None:
        interval_s = float(os.environ.get("SWANLAB_OFFLINE_FLUSH_INTERVAL_S", "2"))
    interval_s = max(0.2, float(interval_s))

    try:
        from swanlab.sdk.internal.core_python.store import DataStoreWriter
    except Exception as e:  # pragma: no cover - version drift
        logger.warning("swanlab offline flush: cannot import DataStoreWriter: %s", e)
        return False

    orig_write = DataStoreWriter.write

    def write(self, data: bytes) -> None:  # type: ignore[no-untyped-def]
        global _last_flush_mono
        orig_write(self, data)
        now = time.monotonic()
        with _lock:
            if (now - _last_flush_mono) < interval_s:
                return
            _last_flush_mono = now
        try:
            self.ensure_flushed()
        except Exception:
            pass

    DataStoreWriter.write = write  # type: ignore[method-assign]
    _installed = True
    logger.info("swanlab offline flush: installed interval=%.1fs", interval_s)
    return True
