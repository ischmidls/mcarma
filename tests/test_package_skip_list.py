"""Tests that import from fits/ must be skipped by the package-only CI job and left out of the public repo.

CI's `package` job copies tests/ next to the installed package, where fits/ does not exist, and deletes the tests
listed in ci.yml; tools/sync_package_repo.py leaves the tests in SKIP_TESTS out of the public repo. A new test that
imports from fits/ but is missing from either list fails that job (2026-12-14, test_lsst_flux_noise.py).
"""
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SYNC = ROOT / "tools" / "sync_package_repo.py"
CI = ROOT / ".github" / "workflows" / "ci.yml"

pytestmark = pytest.mark.skipif(not SYNC.exists(), reason="research tree only (no tools/ in the package repo)")


def fits_importing_tests() -> set[str]:
    return {p.name for p in (ROOT / "tests").glob("test_*.py")
            if re.search(r"""["']fits["']|^\s*(from|import)\s+fits\b""", p.read_text(encoding="utf-8"), re.M)}


def test_skip_list_matches_the_tests_that_import_fits():
    spec = importlib.util.spec_from_file_location("sync_package_repo", SYNC)
    sync = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sync)
    assert fits_importing_tests() == set(sync.SKIP_TESTS)


def test_ci_package_job_deletes_each_of_them():
    removed = set(re.findall(r"rm /tmp/pkgcheck/tests/(test_\w+\.py)", CI.read_text(encoding="utf-8")))
    assert fits_importing_tests() == removed
