#!/usr/bin/env python3
"""Single source of truth for Slipstream's automatic version number.

Version scheme:
    <major>.<minor>.<patch>+<short_sha>[-dirty]

- <major>.<minor> comes from the root `VERSION` file (e.g. `0.1`).
- <patch> is computed automatically as the number of git commits since `VERSION`
  was last modified, so every commit bumps the patch automatically and changing
  `VERSION` (e.g. `0.1` -> `0.2`) resets patch back to `0`.
- When `.git` is absent (e.g. on DGX Sparks synced via `tools/sync.sh`), falls
  back to the generated `.version` snapshot file, and finally to `<base>.0`.

Standard library only.
"""
import argparse
import functools
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

_SNAPSHOT_RE = re.compile(
    r"^(?P<semver>\d+\.\d+\.\d+)(?:\+(?P<sha>[0-9a-fA-F]+)(?P<dirty>-dirty)?)?$"
)


def _read_first_line(path):
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith("#"):
                    return s
    except OSError:
        return None
    return None


def _run_git(root, *args):
    try:
        r = subprocess.run(
            ["git", "-C", root, *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0:
            return r.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def _format_semver(base, patch):
    parts = [p for p in base.split(".") if p.isdigit()]
    if len(parts) >= 3:
        return f"{parts[0]}.{parts[1]}.{int(parts[2]) + patch}"
    if len(parts) == 2:
        return f"{parts[0]}.{parts[1]}.{patch}"
    if len(parts) == 1:
        return f"{parts[0]}.0.{patch}"
    return f"0.0.{patch}"


def _compute_version_info(root):
    root = os.path.abspath(root)
    base = _read_first_line(os.path.join(root, "VERSION")) or "0.0"

    # Prefer live git metadata only when this directory itself is a git checkout.
    if os.path.exists(os.path.join(root, ".git")):
        sha = _run_git(root, "rev-parse", "--short=7", "HEAD")
        if sha:
            ver_status = _run_git(root, "status", "--porcelain", "--", "VERSION") or ""
            tracked_status = _run_git(root, "status", "--porcelain", "--untracked-files=no") or ""
            dirty = bool(tracked_status or ver_status)

            patch = 0
            if not ver_status:
                base_commit = _run_git(root, "log", "-1", "--format=%H", "--", "VERSION")
                if base_commit:
                    cnt = _run_git(root, "rev-list", "--count", f"{base_commit}..HEAD")
                    if cnt and cnt.isdigit():
                        patch = int(cnt)

            semver = _format_semver(base, patch)
            full = f"{semver}+{sha}{'-dirty' if dirty else ''}"
            return {
                "version": full,
                "semver": semver,
                "base": base,
                "patch": patch,
                "sha": sha,
                "dirty": dirty,
                "source": "git",
            }

    # Non-git copy (e.g. synced to DGX Spark via tools/sync.sh): read .version snapshot.
    snap = _read_first_line(os.path.join(root, ".version"))
    if snap:
        m = _SNAPSHOT_RE.match(snap)
        if m:
            semver = m.group("semver")
            patch = int(semver.split(".")[2])
            return {
                "version": snap,
                "semver": semver,
                "base": base,
                "patch": patch,
                "sha": m.group("sha"),
                "dirty": bool(m.group("dirty")),
                "source": "snapshot",
            }
        return {
            "version": snap,
            "semver": _format_semver(base, 0),
            "base": base,
            "patch": 0,
            "sha": None,
            "dirty": snap.endswith("-dirty"),
            "source": "snapshot",
        }

    semver = _format_semver(base, 0)
    return {
        "version": semver,
        "semver": semver,
        "base": base,
        "patch": 0,
        "sha": None,
        "dirty": False,
        "source": "file",
    }


@functools.lru_cache(maxsize=8)
def _cached_version_info(root):
    return _compute_version_info(root)


def get_version_info(root=ROOT, *, use_cache=True):
    root = os.path.abspath(root)
    info = _cached_version_info(root) if use_cache else _compute_version_info(root)
    return dict(info)


def get_version(root=ROOT, *, short=False, use_cache=True):
    info = get_version_info(root=root, use_cache=use_cache)
    return info["semver"] if short else info["version"]


def write_snapshot(root=ROOT):
    """Write `<root>/.version` with the current computed version (idempotent)."""
    root = os.path.abspath(root)
    ver = get_version(root=root, use_cache=False)
    snap_path = os.path.join(root, ".version")
    desired = ver + "\n"
    try:
        if os.path.exists(snap_path) and open(snap_path, encoding="utf-8").read() == desired:
            return ver
    except OSError:
        pass
    with open(snap_path, "w", encoding="utf-8") as f:
        f.write(desired)
    return ver


def main(argv=None):
    ap = argparse.ArgumentParser(description="Show or snapshot the current Slipstream version")
    ap.add_argument("--short", action="store_true", help="print numeric X.Y.Z version only")
    ap.add_argument("--json", action="store_true", help="print full version metadata as JSON")
    ap.add_argument("--write", action="store_true", help="write .version snapshot file at repo root")
    ap.add_argument("--root", default=ROOT, help="repository root directory")
    a = ap.parse_args(argv)
    if a.write:
        ver = write_snapshot(a.root)
        if a.json:
            print(json.dumps(get_version_info(a.root, use_cache=False), indent=2))
        elif a.short:
            print(get_version(a.root, short=True, use_cache=False))
        else:
            print(ver)
        return 0
    info = get_version_info(a.root, use_cache=False)
    if a.json:
        print(json.dumps(info, indent=2))
    elif a.short:
        print(info["semver"])
    else:
        print(info["version"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
