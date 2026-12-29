#!/usr/bin/env python3
"""Unit tests for Slipstream automatic versioning (server/version.py & cmake/version.cmake)."""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import version as ss_version


def _git(cwd, *args):
    r = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return r.stdout.strip()


def _init_repo(path, base_version="0.1"):
    _git(path, "init")
    _git(path, "config", "user.email", "test@slipstream.local")
    _git(path, "config", "user.name", "Test")
    (path / "VERSION").write_text(base_version + "\n", encoding="utf-8")
    (path / "app.py").write_text("x = 1\n", encoding="utf-8")
    _git(path, "add", "VERSION", "app.py")
    _git(path, "commit", "-m", "initial")
    return _git(path, "rev-parse", "--short=7", "HEAD")


def test_git_auto_patch_and_minor_reset(tmp_path):
    sha0 = _init_repo(tmp_path, "0.1")
    info0 = ss_version.get_version_info(tmp_path, use_cache=False)
    assert info0["version"] == f"0.1.0+{sha0}"
    assert info0["semver"] == "0.1.0"
    assert info0["patch"] == 0
    assert info0["dirty"] is False
    assert info0["source"] == "git"

    # Untracked files must not mark the build dirty.
    (tmp_path / "scratch.tmp").write_text("temp\n", encoding="utf-8")
    assert ss_version.get_version_info(tmp_path, use_cache=False)["dirty"] is False

    # Tracked modification marks dirty.
    (tmp_path / "app.py").write_text("x = 2\n", encoding="utf-8")
    dirty_info = ss_version.get_version_info(tmp_path, use_cache=False)
    assert dirty_info["version"] == f"0.1.0+{sha0}-dirty"
    assert dirty_info["dirty"] is True

    # Committing automatically bumps patch to 1 and clears dirty.
    _git(tmp_path, "add", "app.py")
    _git(tmp_path, "commit", "-m", "second commit")
    sha1 = _git(tmp_path, "rev-parse", "--short=7", "HEAD")
    info1 = ss_version.get_version_info(tmp_path, use_cache=False)
    assert info1["version"] == f"0.1.1+{sha1}"
    assert info1["patch"] == 1
    assert info1["dirty"] is False

    # Another commit bumps patch to 2.
    (tmp_path / "app.py").write_text("x = 3\n", encoding="utf-8")
    _git(tmp_path, "add", "app.py")
    _git(tmp_path, "commit", "-m", "third commit")
    sha2 = _git(tmp_path, "rev-parse", "--short=7", "HEAD")
    assert ss_version.get_version(tmp_path, use_cache=False) == f"0.1.2+{sha2}"

    # Bumping VERSION from 0.1 -> 0.2 resets patch automatically to 0.
    (tmp_path / "VERSION").write_text("0.2\n", encoding="utf-8")
    _git(tmp_path, "add", "VERSION")
    _git(tmp_path, "commit", "-m", "bump minor to 0.2")
    sha3 = _git(tmp_path, "rev-parse", "--short=7", "HEAD")
    info3 = ss_version.get_version_info(tmp_path, use_cache=False)
    assert info3["version"] == f"0.2.0+{sha3}"
    assert info3["patch"] == 0

    # Subsequent commit on 0.2 starts at 0.2.1.
    (tmp_path / "app.py").write_text("x = 4\n", encoding="utf-8")
    _git(tmp_path, "add", "app.py")
    _git(tmp_path, "commit", "-m", "first fix on 0.2")
    sha4 = _git(tmp_path, "rev-parse", "--short=7", "HEAD")
    assert ss_version.get_version(tmp_path, use_cache=False) == f"0.2.1+{sha4}"


def test_snapshot_without_git_and_nested_parent_repo(tmp_path):
    # Create a parent git repo and a nested non-git "synced Spark" directory inside it.
    _init_repo(tmp_path, "9.9")
    synced = tmp_path / "synced_spark"
    synced.mkdir()
    (synced / "VERSION").write_text("0.1\n", encoding="utf-8")
    (synced / ".version").write_text("0.1.7+abc1234\n", encoding="utf-8")

    info = ss_version.get_version_info(synced, use_cache=False)
    assert info["version"] == "0.1.7+abc1234"
    assert info["semver"] == "0.1.7"
    assert info["patch"] == 7
    assert info["sha"] == "abc1234"
    assert info["dirty"] is False
    assert info["source"] == "snapshot"


def test_fallback_without_git_or_snapshot(tmp_path):
    (tmp_path / "VERSION").write_text("0.3\n", encoding="utf-8")
    info = ss_version.get_version_info(tmp_path, use_cache=False)
    assert info["version"] == "0.3.0"
    assert info["semver"] == "0.3.0"
    assert info["source"] == "file"


def test_write_snapshot_is_idempotent(tmp_path):
    sha = _init_repo(tmp_path, "0.1")
    v1 = ss_version.write_snapshot(tmp_path)
    assert v1 == f"0.1.0+{sha}"
    snap = tmp_path / ".version"
    assert snap.read_text(encoding="utf-8") == f"0.1.0+{sha}\n"
    mtime1 = snap.stat().st_mtime_ns
    v2 = ss_version.write_snapshot(tmp_path)
    assert v2 == v1
    assert snap.stat().st_mtime_ns == mtime1


def test_cli_and_cmake_version_script(tmp_path):
    r = subprocess.run(
        [sys.executable, os.path.join(HERE, "slipstream.py"), "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    expected = ss_version.get_version(ROOT, use_cache=False)
    assert r.stdout.strip() == f"slipstream {expected}"

    r_json = subprocess.run(
        [sys.executable, os.path.join(HERE, "slipstream.py"), "version", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(r_json.stdout)
    assert data["version"] == expected

    cmake = shutil.which("cmake")
    if cmake:
        out_hdr = tmp_path / "gen" / "slipstream_version.h"
        subprocess.run(
            [
                cmake,
                f"-DROOT={ROOT}",
                f"-DOUT={out_hdr}",
                "-P",
                os.path.join(ROOT, "engine", "cmake", "version.cmake"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        hdr = out_hdr.read_text(encoding="utf-8")
        short = ss_version.get_version(ROOT, short=True, use_cache=False)
        assert f'#define SLIPSTREAM_VERSION "{expected}"' in hdr
        assert f'#define SLIPSTREAM_VERSION_SHORT "{short}"' in hdr
