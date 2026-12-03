"""The shim build's own diagnostics: what it searches and what it reports.

These tests never compile anything.  They pin the arithmetic behind the message
a user sees when ``make shim`` fails on ``jconfig.h``, which is the failure
mode reported on Debian (the header lives in the multiarch directory) and on
any toolchain that does not search it.
"""

from __future__ import annotations

import sysconfig

from multidrop.jpeg._build import (
    HEADER_NAMES,
    Probe,
    abi_defines,
    candidate_dirs,
    refusal,
    run_time_abi,
)

MULTIARCH = sysconfig.get_config_var("MULTIARCH")


def probe_of(**overrides) -> Probe:
    """A probe with plausible defaults, one fact overridden per test."""
    fields: dict = {
        "cc": "cc -pthread",
        "pkg_version": "2.1.5",
        "cflags": (),
        "libs": ("-ljpeg",),
        "reachable": True,
        "first_error": "",
        "headers": tuple((name, f"/usr/include/{name}") for name in HEADER_NAMES),
        "searched": ("/usr/include", "/usr/include/x86_64-linux-gnu"),
        "defines": (("JPEG_LIB_VERSION", "80"), ("LIBJPEG_TURBO_VERSION", "2.1.5")),
        "run_path": "/usr/lib/x86_64-linux-gnu/libjpeg.so.8.2.2",
        "run_abi": 80,
    }
    fields.update(overrides)
    return Probe(**fields)


def test_the_multiarch_directory_is_a_candidate():
    dirs = candidate_dirs([])
    assert "/usr/include" in dirs
    if MULTIARCH:
        assert f"/usr/include/{MULTIARCH}" in dirs


def test_pkg_config_and_cpath_directories_come_first():
    dirs = candidate_dirs(["-I/opt/libjpeg-turbo/include", "-Wall"])
    assert dirs[0] == "/opt/libjpeg-turbo/include"
    assert "/opt/libjpeg-turbo/include" in dirs
    assert "/usr/include" in dirs


def test_cpath_entries_are_candidates_without_duplicates(monkeypatch):
    monkeypatch.setenv("CPATH", "/opt/extra/include:/usr/include")
    dirs = candidate_dirs(["-I/opt/extra/include"])
    assert dirs.count("/opt/extra/include") == 1
    assert "/usr/include" in dirs


def test_abi_defines_are_read_from_jconfig(tmp_path):
    header = tmp_path / "jconfig.h"
    header.write_text("#define JPEG_LIB_VERSION 62\n#define LIBJPEG_TURBO_VERSION 2.1.5\n")
    defines = abi_defines("cc", [f"-I{tmp_path}"])
    assert defines.get("JPEG_LIB_VERSION") == "62"


def test_abi_defines_are_empty_when_the_preprocessor_fails():
    assert abi_defines("false", ["-I/usr/include"]) == {}


def test_the_shared_object_name_decodes_the_library_abi(tmp_path, monkeypatch):
    real = tmp_path / "libjpeg.so.62.0.0"
    real.write_bytes(b"")
    link = tmp_path / "libjpeg.so"
    link.symlink_to(real.name)

    class Done:
        stdout = f"{link}\n"

    monkeypatch.setattr("multidrop.jpeg._build._run", lambda *a, **k: Done())
    assert run_time_abi("cc", ["-ljpeg"]) == (str(real), 62)


def test_a_shared_object_name_we_do_not_know_is_no_opinion(tmp_path, monkeypatch):
    real = tmp_path / "libjpeg.so.9.1.0"
    real.write_bytes(b"")
    link = tmp_path / "libjpeg.so"
    link.symlink_to(real.name)

    class Done:
        stdout = f"{link}\n"

    monkeypatch.setattr("multidrop.jpeg._build._run", lambda *a, **k: Done())
    assert run_time_abi("cc", ["-ljpeg"]) is None


def test_a_header_and_library_abi_that_disagree_is_called_out():
    seen = probe_of(
        defines=(("JPEG_LIB_VERSION", "80"),), run_path="/usr/lib/libjpeg.so.62", run_abi=62
    )
    warning = seen.abi_mismatch
    assert "JPEG_LIB_VERSION 80" in warning and "libjpeg.so.62" in warning
    assert "not a pair" in warning


def test_a_matching_abi_says_nothing():
    assert probe_of().abi_mismatch == ""
    assert probe_of(run_abi=None).abi_mismatch == ""


def test_the_refusal_names_the_header_and_the_packages():
    seen = probe_of(
        reachable=False,
        first_error="fatal error: jconfig.h: No such file or directory",
        headers=(("jpeglib.h", "/usr/include/jpeglib.h"),),
        defines=(),
        run_path="",
        run_abi=None,
    )
    message = refusal(seen)
    assert "cannot include <jconfig.h>" in message
    assert "missing:    jconfig.h" in message
    assert "libjpeg62-turbo-dev" in message and "libjpeg-turbo8-dev" in message
    assert "CPATH=" in message
    assert "jconfig.h: No such file or directory" in message


def test_the_description_lists_the_facts_a_user_needs():
    seen = probe_of(pkg_version=None, libs=("-ljpeg",))
    text = seen.describe()
    assert "no pkg-config entry" in text
    assert "library abi: JPEG_LIB_VERSION 80" in text
    assert "on disk:    jconfig.h -> /usr/include/jconfig.h" in text
