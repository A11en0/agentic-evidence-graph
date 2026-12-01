"""SandGraph multi-hop QA GRPO (step-independent obs + per-step training)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Recipe imports ``src.*``; ensure repo root is on ``sys.path`` before that.
_REPO_ROOT = Path(os.environ.get("SANDGRAPH_REPO_ROOT") or Path(__file__).resolve().parents[4]).expanduser().resolve()
_root_str = str(_REPO_ROOT)
if _root_str not in sys.path:
    sys.path.insert(0, _root_str)
