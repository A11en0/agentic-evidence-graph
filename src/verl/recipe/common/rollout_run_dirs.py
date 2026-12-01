# Copyright (c) SandGraph contributors.
"""Shared rollout / checkpoint run directory layout (``r{N}`` pairing)."""

from __future__ import annotations

import json
import os
import re

_ROLLOUT_RUN_DIR = re.compile(r"^r(\d+)$")
ROLLOUT_META_FILENAME = "rollout_meta.json"
ROLLOUT_RUN_POINTER_FILENAME = "rollout_run_dir.txt"


def is_rollout_run_dir(path: str) -> bool:
    """True if *path* basename is an ``r{N}`` rollout run folder."""
    return bool(_ROLLOUT_RUN_DIR.match(os.path.basename(os.path.normpath(path))))


def rollout_base_dir(configured_dir: str) -> str:
    """Normalize yaml ``rollout_data_dir`` to the parent base (strip trailing ``/rN``)."""
    normalized = os.path.normpath(configured_dir)
    if is_rollout_run_dir(normalized):
        return os.path.dirname(normalized)
    return normalized


def experiment_ckpt_base_dir(configured_dir: str) -> str:
    """Normalize ``default_local_dir`` to experiment base (strip trailing ``/rN``)."""
    normalized = os.path.normpath(configured_dir)
    if is_rollout_run_dir(normalized):
        return os.path.dirname(normalized)
    return normalized


def abs_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(os.getcwd(), path)


def read_text_pointer(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as handle:
            value = handle.read().strip()
    except OSError:
        return None
    return value or None


def paired_ckpt_run_dir(ckpt_base: str, rollout_run_dir: str) -> str:
    """``rollout/.../r{i}`` → ``ckpt_base/r{i}`` (same run id)."""
    run_name = os.path.basename(os.path.normpath(rollout_run_dir))
    return os.path.join(abs_path(ckpt_base), run_name)


def latest_run_dir_with_ckpt(ckpt_base: str) -> str | None:
    """Highest ``r{N}`` under *ckpt_base* that still has a ``global_step_*`` folder."""
    from verl.utils.checkpoint.checkpoint_manager import list_global_step_checkpoint_dirs

    ckpt_base = abs_path(ckpt_base)
    if not os.path.isdir(ckpt_base):
        return None
    best_n = -1
    best_run: str | None = None
    for name in os.listdir(ckpt_base):
        match = _ROLLOUT_RUN_DIR.match(name)
        if not match:
            continue
        ckpt_run = os.path.join(ckpt_base, name)
        if not os.path.isdir(ckpt_run) or not list_global_step_checkpoint_dirs(ckpt_run):
            continue
        run_n = int(match.group(1))
        if run_n > best_n:
            best_n = run_n
            best_run = ckpt_run
    return best_run


def find_latest_ckpt_path_in_run(ckpt_run_dir: str) -> str | None:
    from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path

    return find_latest_ckpt_path(abs_path(ckpt_run_dir))


def find_latest_ckpt_in_experiment(ckpt_base: str) -> str | None:
    """
    Latest ``global_step_*`` within the active run.

    Active run = ``rollout_run_dir.txt`` → ``ckpt_base/r{i}``.
    Fallback: highest ``r{N}`` under *ckpt_base* that has checkpoints.
    """
    ckpt_base = abs_path(ckpt_base)
    rollout_pointer = read_text_pointer(os.path.join(ckpt_base, ROLLOUT_RUN_POINTER_FILENAME))
    if rollout_pointer:
        ckpt_run = paired_ckpt_run_dir(ckpt_base, rollout_pointer)
        if os.path.isdir(ckpt_run):
            latest = find_latest_ckpt_path_in_run(ckpt_run)
            if latest:
                return latest

    ckpt_run = latest_run_dir_with_ckpt(ckpt_base)
    if ckpt_run:
        return find_latest_ckpt_path_in_run(ckpt_run)

    from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path

    return find_latest_ckpt_path(ckpt_base)


def read_rollout_meta(meta_path: str) -> str | None:
    try:
        with open(meta_path, encoding="utf-8") as handle:
            meta = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    run_dir = meta.get("rollout_run_dir")
    if isinstance(run_dir, str) and run_dir.strip():
        return os.path.normpath(run_dir.strip())
    return None


def find_rollout_run_dir_by_step(base_dir: str, global_steps: int) -> str | None:
    """Locate highest ``r*`` that already contains dumps for *global_steps*."""
    if global_steps <= 0 or not os.path.isdir(base_dir):
        return None
    base_dir = abs_path(base_dir)
    best_dir: str | None = None
    best_n = -1
    for name in os.listdir(base_dir):
        match = _ROLLOUT_RUN_DIR.match(name)
        if not match or not os.path.isdir(os.path.join(base_dir, name)):
            continue
        run_dir = os.path.join(base_dir, name)
        if os.path.isfile(os.path.join(run_dir, f"{global_steps}.jsonl")) or os.path.isfile(
            os.path.join(run_dir, f"{global_steps}_predictions.json")
        ) or os.path.isfile(os.path.join(run_dir, f"{global_steps}_grpo_groups.json")):
            n = int(match.group(1))
            if n > best_n:
                best_n = n
                best_dir = run_dir
    return best_dir


def resolve_rollout_pointer(pointer: str, rollout_base: str) -> str:
    """Resolve pointer values that may be ``rN``, a relative path, or absolute."""
    normalized = os.path.normpath(pointer.strip())
    if not is_rollout_run_dir(normalized):
        return normalized
    if os.path.isabs(normalized):
        return normalized
    if os.path.dirname(normalized):
        return abs_path(normalized)
    return os.path.join(abs_path(rollout_base), os.path.basename(normalized))


def rollout_dir_for_resume(
    *,
    rollout_base: str,
    ckpt_base: str,
    resume_ckpt_folder: str,
    ckpt_run_dir: str,
) -> str:
    run_dir = read_rollout_meta(os.path.join(resume_ckpt_folder, ROLLOUT_META_FILENAME))
    if run_dir:
        return run_dir
    if is_rollout_run_dir(ckpt_run_dir):
        return os.path.join(abs_path(rollout_base), os.path.basename(ckpt_run_dir))
    step = int(resume_ckpt_folder.rsplit("global_step_", 1)[-1])
    legacy = find_rollout_run_dir_by_step(rollout_base, step)
    if legacy:
        return legacy
    pointer = read_text_pointer(os.path.join(ckpt_base, ROLLOUT_RUN_POINTER_FILENAME))
    if pointer:
        return resolve_rollout_pointer(pointer, rollout_base)
    return os.path.join(abs_path(rollout_base), os.path.basename(ckpt_run_dir))


def allocate_rollout_run_dir(base_dir: str) -> str:
    """Create ``{base_dir}/r{N+1}`` where *N* is the largest existing ``r*`` subfolder.

    Uses exclusive ``os.mkdir`` (no ``exist_ok``). If another process already
    created that ``r{N}``, retry with ``N+1`` so concurrent jobs cannot share a
    run directory.
    """
    base_dir = abs_path(base_dir)
    os.makedirs(base_dir, exist_ok=True)
    next_n = 1
    for name in os.listdir(base_dir):
        match = _ROLLOUT_RUN_DIR.match(name)
        if match and os.path.isdir(os.path.join(base_dir, name)):
            next_n = max(next_n, int(match.group(1)) + 1)

    while True:
        run_dir = os.path.join(base_dir, f"r{next_n}")
        try:
            os.mkdir(run_dir)
        except FileExistsError:
            next_n += 1
            continue
        return run_dir


def resolve_experiment_run_dirs(
    *,
    rollout_configured_dir: str,
    ckpt_configured_dir: str,
    resume_mode: str,
    resume_from_path: str | None = None,
) -> tuple[str, str, str | None]:
    """Return ``(rollout_run_dir, ckpt_run_dir, resume_global_step_folder)``."""
    rollout_base = rollout_base_dir(rollout_configured_dir)
    ckpt_base = experiment_ckpt_base_dir(ckpt_configured_dir)

    rollout_norm = os.path.normpath(rollout_configured_dir)
    if is_rollout_run_dir(rollout_norm):
        rollout_run_dir = abs_path(rollout_norm)
        ckpt_run_dir = os.path.join(abs_path(ckpt_base), os.path.basename(rollout_run_dir))
        resume_folder: str | None = None
        if resume_mode == "auto":
            resume_folder = find_latest_ckpt_path_in_run(ckpt_run_dir)
        elif resume_mode == "resume_path" and resume_from_path:
            resume_folder = abs_path(resume_from_path)
        os.makedirs(rollout_run_dir, exist_ok=True)
        os.makedirs(ckpt_run_dir, exist_ok=True)
        return rollout_run_dir, ckpt_run_dir, resume_folder

    resume_folder = None
    if resume_mode == "resume_path":
        if not resume_from_path:
            raise ValueError("resume_from_path is required when resume_mode=resume_path")
        resume_folder = abs_path(resume_from_path)
        ckpt_run_dir = os.path.dirname(resume_folder)
        if not is_rollout_run_dir(ckpt_run_dir):
            ckpt_run_dir = abs_path(ckpt_base)
        rollout_run_dir = rollout_dir_for_resume(
            rollout_base=rollout_base,
            ckpt_base=ckpt_base,
            resume_ckpt_folder=resume_folder,
            ckpt_run_dir=ckpt_run_dir,
        )
    elif resume_mode == "auto":
        resume_folder = find_latest_ckpt_in_experiment(ckpt_base)
        if resume_folder:
            ckpt_run_dir = os.path.dirname(resume_folder)
            if not is_rollout_run_dir(ckpt_run_dir):
                ckpt_run_dir = abs_path(ckpt_base)
            rollout_run_dir = rollout_dir_for_resume(
                rollout_base=rollout_base,
                ckpt_base=ckpt_base,
                resume_ckpt_folder=resume_folder,
                ckpt_run_dir=ckpt_run_dir,
            )
        else:
            rollout_run_dir = allocate_rollout_run_dir(rollout_base)
            ckpt_run_dir = os.path.join(abs_path(ckpt_base), os.path.basename(rollout_run_dir))
    else:
        rollout_run_dir = allocate_rollout_run_dir(rollout_base)
        ckpt_run_dir = os.path.join(abs_path(ckpt_base), os.path.basename(rollout_run_dir))

    os.makedirs(rollout_run_dir, exist_ok=True)
    os.makedirs(ckpt_run_dir, exist_ok=True)
    return rollout_run_dir, ckpt_run_dir, resume_folder


def save_rollout_run_meta(
    checkpoint_folder: str,
    *,
    rollout_run_dir: str,
    global_steps: int,
    experiment_ckpt_root: str | None = None,
) -> None:
    """Persist rollout dump path beside actor ckpt for resume."""
    os.makedirs(checkpoint_folder, exist_ok=True)
    meta_path = os.path.join(checkpoint_folder, ROLLOUT_META_FILENAME)
    payload = {
        "rollout_run_dir": abs_path(rollout_run_dir),
        "global_steps": int(global_steps),
    }
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    if experiment_ckpt_root:
        os.makedirs(experiment_ckpt_root, exist_ok=True)
        pointer_path = os.path.join(abs_path(experiment_ckpt_root), ROLLOUT_RUN_POINTER_FILENAME)
        with open(pointer_path, "w", encoding="utf-8") as handle:
            handle.write(payload["rollout_run_dir"])
            handle.write("\n")
