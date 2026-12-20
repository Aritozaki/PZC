#!/usr/bin/env python3
"""Compare a zeta3pcf binary with an independent ordered-triplet reference.

usage: test_counts.py PATH_TO_BINARY   (CPU test build or GPU build; needs numpy)
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

BOX = 100.0


def legs(a, b):
    d = b[None, :, :] - a[:, None, :]
    d -= BOX * np.rint(d / BOX)
    return d, np.linalg.norm(d, axis=2)


def reference(vertex, first, second, rmin, rmax, nr, nphi, skip):
    """Histogram of ORDERED (vertex, leg1, leg2). skip names identical catalogues."""
    u, ru = legs(vertex, first)
    v, rv = legs(vertex, second)
    edges = np.linspace(rmin, rmax, nr + 1)
    hist = np.zeros((nr, nr, nphi), dtype=np.int64)
    for p in range(len(vertex)):
        ok = np.ones((len(first), len(second)), dtype=bool)
        ok &= ((ru[p] >= rmin) & (ru[p] < rmax) & (ru[p] > 0))[:, None]
        ok &= ((rv[p] >= rmin) & (rv[p] < rmax) & (rv[p] > 0))[None, :]
        if "12" in skip:
            np.fill_diagonal(ok, False)
        if "v1" in skip:
            ok[p, :] = False
        if "v2" in skip:
            ok[:, p] = False
        s, t = np.nonzero(ok)
        mu = np.sum(u[p, s] * v[p, t], axis=1) / (ru[p, s] * rv[p, t])
        phi = np.arccos(np.clip(mu, -1, 1))
        bp = np.minimum((phi / np.pi * nphi).astype(int), nphi - 1)
        b1 = np.searchsorted(edges, ru[p, s], side="right") - 1
        b2 = np.searchsorted(edges, rv[p, t], side="right") - 1
        np.add.at(hist, (b1, b2, bp), 1)
    return hist


def run(binary, data, rand, rmin, rmax, nr, nphi, isosceles, batch, precision="double"):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        np.savetxt(tmp / "d.txt", data, fmt="%.17g")
        np.savetxt(tmp / "r.txt", rand, fmt="%.17g")
        cmd = [binary, "--data", tmp / "d.txt", "--randoms", tmp / "r.txt", "--box", BOX,
               "--rmin", rmin, "--rmax", rmax, "--nr", nr, "--nphi", nphi,
               "--batch", batch, "--precision", precision, "--out", tmp / "z.txt"]
        if isosceles:
            cmd.append("--isosceles")
        subprocess.run([str(c) for c in cmd], check=True, capture_output=True)
        return np.loadtxt(tmp / "z.txt", ndmin=2)


def check_ini_and_layout(binary):
    """A parameter file gives the same table as flags; flags override the file; columns are aligned."""
    rng = np.random.default_rng(5)
    data, rand = rng.uniform(0, BOX, (60, 3)), rng.uniform(0, BOX, (80, 3))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        np.savetxt(tmp / "d.txt", data)
        np.savetxt(tmp / "r.txt", rand)
        (tmp / "p.ini").write_text(
            f"# comment\ndata = {tmp}/d.txt   ; trailing comment\nrandoms = {tmp}/r.txt\n"
            f"output = {tmp}/ini.txt\nbox = {BOX}\nrmin = 5\nrmax = 40\nnr = 3\nnphi = 4\nIsosceles = yes\n")

        def go(*args):
            subprocess.run([str(binary), *map(str, args)], check=True, capture_output=True)

        go(tmp / "p.ini")
        go("--data", tmp / "d.txt", "--randoms", tmp / "r.txt", "--box", BOX, "--rmin", 5, "--rmax", 40,
           "--nr", 3, "--nphi", 4, "--isosceles", "--out", tmp / "flags.txt")
        assert (tmp / "ini.txt").read_text() == (tmp / "flags.txt").read_text()
        go(tmp / "p.ini", "--isosceles", "false", "--out", tmp / "full.txt")
        assert len(np.loadtxt(tmp / "full.txt")) == 6 * 4 and len(np.loadtxt(tmp / "ini.txt")) == 3 * 4
        for bad in ("nr = 3\nnr = 4\n", "bogus = 1\n", "box 100\n"):
            (tmp / "bad.ini").write_text(bad)
            assert subprocess.run([str(binary), str(tmp / "bad.ini")], capture_output=True).returncode != 0
        lines = [l for l in (tmp / "full.txt").read_text().splitlines() if not l.startswith("# ") or "r1_lo" in l]
        assert len({len(l) for l in lines if not l.startswith("#") or "r1_lo" in l}) == 1, "ragged columns"
    print("ok  parameter file, command-line override and aligned columns")


def check_analytic_randoms(binary):
    """Monte Carlo check of the closed-form RRR: uniform points must give zeta = 0."""
    rng = np.random.default_rng(2)
    data, rand = rng.uniform(0, BOX, (600, 3)), rng.uniform(0, BOX, (600, 3))
    table = run(binary, data, rand, 10, 50, 2, 3, False, 2**30)
    D = len(data)
    measured = table[:, 6] / (table[:, 9] * D * (D - 1) * (D - 2)
                              / (len(rand) * (len(rand) - 1) * (len(rand) - 2)))
    assert np.all(np.abs(measured - 1) < 0.03), ("DDD/analytic", measured)
    assert np.all(np.abs(table[:, 10]) < 0.05), ("zeta", table[:, 10])
    print(f"ok  uniform points: max |DDD/analytic - 1| = {np.abs(measured - 1).max():.4f}, "
          f"max |zeta| = {np.abs(table[:, 10]).max():.4f}")


def check_single_precision(binary):
    """precision=single: radial shapes are exact, phi bins can differ only at the edges."""
    rng = np.random.default_rng(7)
    centres = rng.uniform(0, BOX, (5, 3))
    data = (centres[rng.integers(0, 5, 150)] + rng.normal(0, 12, (150, 3))) % BOX
    rand = rng.uniform(0, BOX, (200, 3))
    for isosceles in (False, True):
        nr, nphi = 4, 12
        exact = run(binary, data, rand, 0, 50, nr, nphi, isosceles, 2**30, "double")
        fast = run(binary, data, rand, 0, 50, nr, nphi, isosceles, 2**30, "single")
        assert exact.shape == fast.shape
        assert np.array_equal(exact[:, :6], fast[:, :6]), "bin edges differ"
        for col, name in ((6, "DDD"), (7, "DDR")):
            e, f = exact[:, col].reshape(-1, nphi), fast[:, col].reshape(-1, nphi)
            assert np.array_equal(e.sum(1), f.sum(1)), (name, "totals over phi differ")
            assert np.all(np.abs(e - f) <= np.maximum(2, 1e-5 * e)), (name, "phi bins differ")
        for col in (8, 9):
            assert np.array_equal(exact[:, col], fast[:, col]), "analytic columns differ"
        print(f"ok  single precision (isosceles={isosceles}): "
              f"{int((exact[:, 6:8] != fast[:, 6:8]).sum())} of {exact[:, 6:8].size} counts moved a phi bin")


def check_box_warning(binary):
    """A catalogue that fills only a small part of `box` must produce a warning."""
    rng = np.random.default_rng(6)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        np.savetxt(tmp / "small.txt", rng.uniform(0, 0.3 * BOX, (60, 3)))
        np.savetxt(tmp / "full.txt", rng.uniform(0, BOX, (60, 3)))

        def stderr(d):
            done = subprocess.run([str(binary), "--data", str(tmp / d), "--randoms", str(tmp / "full.txt"),
                                   "--box", str(BOX), "--rmin", "5", "--rmax", "20", "--nr", "2",
                                   "--nphi", "2", "--out", str(tmp / "o.txt")], capture_output=True)
            assert done.returncode == 0, done.stderr.decode()
            return done.stderr.decode()
        assert "warning" in stderr("small.txt")
        assert "warning" not in stderr("full.txt")
    print("ok  warning when the data fill only part of the box")


def main(binary):
    check_box_warning(binary)
    check_ini_and_layout(binary)
    check_single_precision(binary)
    check_analytic_randoms(binary)
    rng = np.random.default_rng(1)
    # Clustered data with points near the faces, so wrapping is exercised.
    centres = rng.uniform(0, BOX, (6, 3))
    data = (centres[rng.integers(0, 6, 70)] + rng.normal(0, 9, (70, 3))) % BOX
    rand = rng.uniform(0, BOX, (90, 3))
    D, R = len(data), len(rand)

    for rmin, rmax, nr, nphi in [(0, 50, 4, 6), (5, 35, 3, 5), (10, 40, 1, 1)]:
        ddd = reference(data, data, data, rmin, rmax, nr, nphi, ("12", "v1", "v2"))
        # Ordered DDR with the random point at each of the three vertex types.
        ddr = (reference(data, data, rand, rmin, rmax, nr, nphi, ("v1",))
               + reference(data, rand, data, rmin, rmax, nr, nphi, ("v2",))
               + reference(rand, data, data, rmin, rmax, nr, nphi, ("12",)))
        shell = 4 * np.pi / 3 * np.diff(np.linspace(rmin, rmax, nr + 1) ** 3)
        dmu = -np.diff(np.cos(np.linspace(0, np.pi, nphi + 1)))
        for isosceles in (False, True):
            for batch in (37, 2**30):
                table = run(binary, data, rand, rmin, rmax, nr, nphi, isosceles, batch)
                shapes = [(a, b) for a in range(nr) for b in range(a, nr)
                          if a == b or not isosceles]
                assert len(table) == len(shapes) * nphi
                for row, (b1, b2, p) in zip(table, [(a, b, p) for a, b in shapes for p in range(nphi)]):
                    # Output legs are unordered. The reference holds both leg
                    # orders, so [b1, b2] already counts each leg pair once
                    # off the diagonal and twice on it.
                    same = b1 == b2
                    want_ddd = ddd[b1, b2, p] // (2 if same else 1)
                    want_ddr = ddr[b1, b2, p] // (2 if same else 1)
                    assert row[6] == want_ddd, ("DDD", b1, b2, p, row[6], want_ddd)
                    assert row[7] == want_ddr, ("DDR", b1, b2, p, row[7], want_ddr)
                    f = shell[b1] * shell[b2] * dmu[p] / 2 / BOX**6 / (2 if same else 1)
                    assert np.isclose(row[8], 3 * D * R * (R - 1) * f, rtol=1e-12)
                    assert np.isclose(row[9], R * (R - 1) * (R - 2) * f, rtol=1e-12)
                    z = (row[6] / (D * (D - 1) * (D - 2)) - 3 * row[7] / (3 * D * (D - 1) * R)) / f + 2
                    assert np.isclose(row[10], z, rtol=1e-10, atol=1e-10)
        print(f"ok  rmin={rmin} rmax={rmax} nr={nr} nphi={nphi} (full and isosceles)")


if __name__ == "__main__":
    main(sys.argv[1])
