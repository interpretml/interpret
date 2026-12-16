# Copyright (c) 2023 The InterpretML Contributors
# Distributed under the MIT software license

import numpy as np
import pytest
from interpret.utils import _native
from interpret.utils._native import Native
from scipy.stats import normaltest, shapiro


def test_mean():
    native = Native.get_native_singleton()
    tensor = np.array([[1.5, 2.5], [3.5, 4.5], [5.5, 6.5]], np.float64)
    means = native.safe_mean(tensor)

    assert np.allclose(np.average(tensor, axis=0), means)


def test_stddev():
    native = Native.get_native_singleton()
    tensor = np.array([[1.5, 2.5], [3.5, 4.5], [5.5, 6.5]], np.float64)
    stddevs = native.safe_stddev(tensor)

    assert np.allclose(np.std(tensor, axis=0), stddevs)


def test_hist():
    np.random.seed(0)
    X_col = np.random.random_sample((1000,))
    counts, vals = np.histogram(X_col, bins="doane")

    X_col = np.concatenate(([np.nan], X_col))

    native = Native.get_native_singleton()
    n_cuts = native.get_histogram_cut_count(X_col)

    cuts = native.cut_uniform(X_col, n_cuts)
    bin_indexes = native.discretize(X_col, cuts)
    bin_counts = np.bincount(bin_indexes, minlength=len(cuts) + 2)
    edges = np.concatenate(([np.nanmin(X_col)], cuts, [np.nanmax(X_col)]))

    assert bin_counts[0] == 1
    assert np.sum(bin_counts) == 1000 + 1
    bin_counts = bin_counts[1:]

    assert np.array_equal(counts, bin_counts)
    assert np.allclose(vals, edges)


def test_cut_winsorized():
    np.random.seed(0)
    X_col = np.arange(-10, 90)
    X_col = np.concatenate(
        ([np.nan], [-np.inf], [-np.inf], X_col, [np.inf], [np.inf], [np.inf])
    )

    native = Native.get_native_singleton()

    cuts = native.cut_winsorized(X_col, 10)
    bin_indexes = native.discretize(X_col, cuts)
    bin_counts = np.bincount(bin_indexes, minlength=len(cuts) + 2)

    assert len(cuts) == 10
    assert np.sum(bin_counts) == 106
    assert bin_counts[0] == 1


def test_suggest_graph_bound():
    native = Native.get_native_singleton()
    cuts = [25, 50, 75]
    (low_graph_bound, high_graph_bound) = native.suggest_graph_bounds(cuts, 24, 76)
    assert low_graph_bound == 24
    assert high_graph_bound == 76


def test_suggest_graph_bound_no_min_max():
    native = Native.get_native_singleton()
    cuts = [25, 50, 75]
    (low_graph_bound, high_graph_bound) = native.suggest_graph_bounds(cuts)
    assert low_graph_bound < 25
    assert high_graph_bound > 75


def test_suggest_graph_bound_no_cuts():
    native = Native.get_native_singleton()
    cuts = []
    (low_graph_bound, high_graph_bound) = native.suggest_graph_bounds(cuts, 24, 76)
    assert low_graph_bound == 24
    assert high_graph_bound == 76


def test_gaussian_random_number_generator():
    # Tests normality of the gaussian RNG with shapiro and D'Agostino/Pearson's tests.
    # Caution: can fail with extremely low probability. TODO: Harsha calculate this failure prob.

    stddevs = [1, 2]
    n_iter = 1000

    native = Native.get_native_singleton()

    for std in stddevs:
        norm_results, shapiro_results = [], []
        for _i in range(n_iter):
            rands = native.generate_gaussian_random(None, std, count=1000)
            norm_results.append(normaltest(rands).pvalue > 0.05)
            shapiro_results.append(shapiro(rands).pvalue > 0.05)

        assert 0.9 < np.mean(norm_results) < 0.99
        assert 0.9 < np.mean(shapiro_results) < 0.99


@pytest.fixture
def windows_x64_library(monkeypatch, tmp_path):
    """Fake Windows install that only bundles the x64 library."""
    package_path = tmp_path / "interpret"
    (package_path / "utils").mkdir(parents=True)
    lib_path = package_path / "root" / "bld" / "lib"
    lib_path.mkdir(parents=True)
    lib_file = lib_path / "libebm_win_x64.dll"
    lib_file.touch()

    monkeypatch.setattr(_native, "__file__", str(package_path / "utils" / "_native.py"))
    monkeypatch.setattr(_native.sys, "base_prefix", str(tmp_path))
    monkeypatch.setattr(_native.struct, "calcsize", lambda _: 8)
    monkeypatch.setattr(_native.platform, "system", lambda: "Windows")
    return lib_file


@pytest.mark.parametrize("machine", ["AMD64", "ARM64"])
def test_ebm_lib_path_windows_x64_python(monkeypatch, windows_x64_library, machine):
    # x64 Python on ARM64 Windows reports the ARM64 host machine
    monkeypatch.setattr(_native.platform, "machine", lambda: machine)
    monkeypatch.setattr(_native.sysconfig, "get_platform", lambda: "win-amd64")

    assert windows_x64_library.samefile(Native._get_ebm_lib_path())


@pytest.mark.usefixtures("windows_x64_library")
def test_ebm_lib_path_windows_arm64_python(monkeypatch):
    # native ARM64 Python cannot load the x64 library
    monkeypatch.setattr(_native.platform, "machine", lambda: "ARM64")
    monkeypatch.setattr(_native.sysconfig, "get_platform", lambda: "win-arm64")

    with pytest.raises(OSError, match="Could not find libebm"):
        Native._get_ebm_lib_path()
