#!/usr/bin/env python3
"""Compare a 2PCF binary (xi2pcf / xi2pcf_cpu_test) with an independent NumPy reference.

usage: test_pairs.py PATH_TO_BINARY   (needs numpy)
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

BOX = 100.0


def distances(a, b):
    d = b[None, :, :] - a[:, None, :]
    d -= BOX * np.rint(d / BOX)
    return np.linalg.norm(d, axis=2)


def histogram(r, rmin, rmax, nr):
    """Counts of the distances r in nr linear bins of [rmin, rmax); r == 0 is excluded."""
    r = r[(r > 0) & (r >= rmin) & (r < rmax)]
    return np.bincount(np.minimum(((r - rmin) / (rmax - rmin) * nr).astype(int), nr - 1), minlength=nr)


def reference(data, rand, rmin, rmax, nr):
    iu, ir = np.triu_indices(len(data), 1), np.triu_indices(len(rand), 1)
    dd = histogram(distances(data, data)[iu], rmin, rmax, nr)
    dr = histogram(distances(data, rand).ravel(), rmin, rmax, nr)
    rr = histogram(distances(rand, rand)[ir], rmin, rmax, nr)
    return dd, dr, rr


def run(binary, data, rand, rmin, rmax, nr, batch=2**30, extra=(), expect_ok=True):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        np.savetxt(tmp / "d.txt", data, fmt="%.17g")
        np.savetxt(tmp / "r.txt", rand, fmt="%.17g")
        cmd = [binary, "--data", tmp / "d.txt", "--randoms", tmp / "r.txt", "--box", BOX,
               "--rmin", rmin, "--rmax", rmax, "--nr", nr, "--batch", batch,
               "--out", tmp / "xi.txt", *extra]
        done = subprocess.run([str(c) for c in cmd], capture_output=True)
        if not expect_ok:
            return done.returncode
        assert done.returncode == 0, done.stderr.decode()
        return np.loadtxt(tmp / "xi.txt", ndmin=2)


def check_counts_and_estimator(binary):
    rng = np.random.default_rng(1)
    centres = rng.uniform(0, BOX, (6, 3))
    # Clustered data, some points outside [0, BOX), on faces or corners, and a duplicate point.
    data = centres[rng.integers(0, 6, 300)] + rng.normal(0, 9, (300, 3))
    data[:30] += BOX * rng.integers(-2, 3, (30, 3))
    data[:3] = [[0, 0, 0], [BOX, BOX, BOX], [BOX - 1e-12, 0, 0]]
    data[10] = data[11]
    rand = rng.uniform(-10, BOX + 10, (400, 3))
    D, R = len(data), len(rand)
    for rmin, rmax, nr in [(0, 50, 7), (5, 35, 4), (10, 40, 1)]:
        dd, dr, rr = reference(data, rand, rmin, rmax, nr)
        for batch in (37, 2**30):
            t = run(binary, data, rand, rmin, rmax, nr, batch)
            assert len(t) == nr
            assert np.array_equal(t[:, 2], dd), ("DD", t[:, 2], dd)
            assert np.array_equal(t[:, 3], dr), ("DR", t[:, 3], dr)
            assert np.array_equal(t[:, 4], rr), ("RR", t[:, 4], rr)
            dr_ = (rmax - rmin) / nr
            lo, hi = rmin + dr_ * np.arange(nr), rmin + dr_ * (np.arange(1, nr + 1))
            assert np.allclose(t[:, 0], lo) and np.allclose(t[:, 1], hi)
            exact = 4 * np.pi / 3 * (hi**3 - lo**3) / BOX**3 * R * (R - 1) / 2
            assert np.allclose(t[:, 5], exact, rtol=1e-12)
            ls = (dd / (D * (D - 1) / 2) - 2 * dr / (D * R) + rr / (R * (R - 1) / 2)) / (rr / (R * (R - 1) / 2))
            assert np.allclose(t[:, 6], ls, rtol=1e-10, atol=1e-10), ("xi", t[:, 6], ls)
        # rr = analytic: the RR column is nan and the exact RR replaces it.
        t = run(binary, data, rand, rmin, rmax, nr, extra=["--rr", "analytic"])
        assert np.all(np.isnan(t[:, 4])) and np.array_equal(t[:, 2], dd) and np.array_equal(t[:, 3], dr)
        nat = (dd / (D * (D - 1) / 2) - 2 * dr / (D * R) + exact / (R * (R - 1) / 2)) / (exact / (R * (R - 1) / 2))
        assert np.allclose(t[:, 6], nat, rtol=1e-10, atol=1e-10)
        print(f"ok  rmin={rmin} rmax={rmax} nr={nr}: DD, DR, RR exact; Landy-Szalay and analytic RR")


def check_uniform(binary):
    """Uniform points: counted RR must match the exact RR, and xi must be close to 0."""
    rng = np.random.default_rng(2)
    data, rand = rng.uniform(0, BOX, (900, 3)), rng.uniform(0, BOX, (900, 3))
    t = run(binary, data, rand, 5, 50, 6)
    ratio = t[:, 4] / t[:, 5]
    assert np.all(np.abs(ratio - 1) < 0.05), ("RR/RR_exact", ratio)
    assert np.all(np.abs(t[:, 6]) < 0.08), ("xi", t[:, 6])
    print(f"ok  uniform points: max |RR/RR_exact - 1| = {np.abs(ratio - 1).max():.4f}, max |xi| = {np.abs(t[:, 6]).max():.4f}")


def check_ini_and_errors(binary):
    rng = np.random.default_rng(5)
    data, rand = rng.uniform(0, BOX, (60, 3)), rng.uniform(0, BOX, (80, 3))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        np.savetxt(tmp / "d.txt", data)
        np.savetxt(tmp / "r.txt", rand)
        (tmp / "p.ini").write_text(
            f"# comment\ndata = {tmp}/d.txt   ; trailing comment\nrandoms = {tmp}/r.txt\n"
            f"output = {tmp}/ini.txt\nbox = {BOX}\nrmin = 5\nrmax = 40\nnr = 6\nRR = count\n")

        def go(*args):
            return subprocess.run([str(binary), *map(str, args)], capture_output=True)

        assert go(tmp / "p.ini").returncode == 0
        flags = go("--data", tmp / "d.txt", "--randoms", tmp / "r.txt", "--box", BOX, "--rmin", 5,
                   "--rmax", 40, "--nr", 6, "--out", tmp / "flags.txt")
        assert flags.returncode == 0
        assert (tmp / "ini.txt").read_text() == (tmp / "flags.txt").read_text()
        assert go(tmp / "p.ini", "--nr", 3, "--out", tmp / "three.txt").returncode == 0
        assert len(np.loadtxt(tmp / "three.txt")) == 3
        for bad in ("nr = 3\nnr = 4\n", "bogus = 1\n", "box 100\n", "rr = maybe\n"):
            (tmp / "bad.ini").write_text(bad)
            assert go(tmp / "bad.ini").returncode != 0, bad
        assert go(tmp / "p.ini", "--rmax", 60).returncode != 0  # rmax > box/2
        # Aligned columns: every table row has the same length.
        rows = [l for l in (tmp / "ini.txt").read_text().splitlines() if not l.startswith("#")]
        assert len({len(l) for l in rows}) == 1, "ragged columns"
    print("ok  parameter file, command-line override, errors and aligned columns")


def main(binary):
    check_ini_and_errors(binary)
    check_counts_and_estimator(binary)
    check_uniform(binary)


if __name__ == "__main__":
    main(sys.argv[1])
