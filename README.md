# PZC

Periodic-box correlation functions on the GPU (CUDA): the connected 3PCF (`pzc`) and the
2PCF (`pzc2`, see "2PCF" below).

Brute-force connected three-point correlation function ζ(r1, r2, φ) for a
periodic cubic box, on the GPU. DDD and DDR are counted from the catalogues;
DRR and RRR are analytic.

## Build

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build -j
ctest --test-dir build --output-on-failure   # needs numpy
```

Set `CMAKE_CUDA_ARCHITECTURES` for your GPU (86 is the RTX 30 series). If nvcc
rejects your compiler, add `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-10`.
`-DZETA_BUILD_GPU=OFF` builds only the CPU test binary.

## Install (optional)

To run `pzc` from any folder, install it into your home directory (no sudo):

```bash
cmake --install build --prefix ~/.local
export PATH="$HOME/.local/bin:$PATH"     # once; add the line to ~/.bashrc
```

This installs `pzc` (3PCF), `pzc2` (2PCF) and templates at `~/.local/share/pzc/parameter.ini`
and `parameter_2pcf.ini`. Then,
in a folder with your catalogues:

```bash
cp ~/.local/share/pzc/parameter.ini .    # edit it
pzc parameter.ini
```

Re-run `cmake --build build -j && cmake --install build --prefix ~/.local`
after updating the code. Without installing, use `./build/zeta3pcf` instead of `pzc`.

## Run

Edit `parameter.ini`, which lists every option with comments, and run

```bash
pzc parameter.ini
```

Catalogues are text files with x, y, z in the first three columns (`#` starts a
comment line). Options in the file can be overridden on the command line, for
example `pzc parameter.ini --rmax 120 --isosceles true`.

| parameter | meaning |
|---|---|
| `data`, `randoms` | catalogue files |
| `output` | output table (default `zeta.txt`) |
| `box` | side length of the periodic box |
| `rmin`, `rmax` | range of the legs r1 and r2; `rmax` must not exceed box/2 |
| `nr` | number of linear radial bins |
| `nphi` | number of linear bins in the angle φ, 0° to 180° |
| `isosceles` | `true` keeps only r1 bin = r2 bin |
| `precision` | `double` (default) or `single`, see below |
| `batch` | approximate operations per GPU launch |

### Precision

`precision = double` is exact and the default. `precision = single` runs only
the angle test of the pair step in single precision (the unit vectors of the
legs are computed in double, rounded to float, and the cosine is a plain dot
product). The neighbour search and the radial binning always stay in double,
so the radial bins, and therefore the counts summed over φ for every (r1, r2),
are identical in both modes. A pair whose cos φ lies within about 1e-7 of a φ
bin edge can fall into the neighbouring φ bin. Consumer GPUs run double at a
small fraction of the single rate, so single can be faster; whether it is, on
your card, is for you to time, and the result of the run is written into the
output header (`precision=...`). `double` is the reference.

The output has fixed-width, right-aligned columns:
`r1_lo r1_hi r2_lo r2_hi phi_lo phi_hi DDD DDR DRR RRR zeta`.

## Definitions

A *configuration* is a vertex with an unordered pair of legs, the
minimum-image vectors to the other two points. r1 ≤ r2 are the leg lengths and φ
is the angle between them. Bins are linear: r in [rmin, rmax) with `nr` bins,
φ in [0°, 180°] with `nphi` bins. Legs of zero length are ignored.

## Algorithm and double counting

For every vertex (each data point, then each random point):

1. Test every point of the catalogue and keep the legs with length in
   [rmin, rmax), grouped by radial bin.
2. Pair the kept legs. Two legs from the same catalogue are paired as s < t.

So each (vertex, unordered leg pair) appears exactly once: a triplet enters once
for each vertex whose two legs are in range. An equilateral triangle therefore
contributes three times, and the analytic counts follow the same convention.
Only b1 <= b2 is written out. On the diagonal b1 = b2, which holds the
isosceles triangles, the two leg orders are the same entry. `--isosceles` pairs
legs within one radial bin only, which is less work.

This is brute force: no tree, grid or binning approximation.

## Analytic DRR and RRR

Put a vertex at the origin, with legs **a** and **b** to two points distributed
uniformly in the volume V. Because rmax ≤ L/2, the ball of radius rmax does not
overlap its periodic images, so the legs are ordinary vectors in ℝ³. Choose the
polar axis of **b** along **a**:

    d³a d³b = (4π a² da) (2π b² db sin φ dφ)

Integrating over one bin and dividing by V² gives the probability for an ordered
leg pair:

    P = (V1/V) (V2/V) (cos φlo − cos φhi)/2,     Vn = 4π (r_hi³ − r_lo³)/3

For unordered legs, both orders fall in the bin (b1, b2) when b1 ≠ b2, but the
two orders are one and the same event set when b1 = b2. Per vertex this gives

    f(b1, b2, φ) = s V1 V2 (cos φlo − cos φhi) / (2 V²),   s = 1 (b1 ≠ b2), 1/2 (b1 = b2)

so that

    RRR = N_R (N_R−1)(N_R−2) · f
    DRR = 3 N_D · N_R (N_R−1) · f

The 3 counts the data point at each of the three vertex types. All three give
the same integral because the periodic box is translation invariant, so DRR is
exact for any data distribution.

This is the periodic-box method of Pearson & Samushia (2019,
[arXiv:1903.09715](https://arxiv.org/abs/1903.09715)). They bin in the third
side r3, which needs sphere-overlap volumes and a quadrature over r1. Binning
in φ makes the integral factorise, so no quadrature is needed.

## Estimator

    ddd = DDD / [N_D (N_D−1)(N_D−2)]
    ddr = DDR / [3 N_D (N_D−1) N_R]
    drr = rrr = f

    ζ = (ddd − 3 ddr + 3 drr − rrr) / rrr = (ddd − 3 ddr)/f + 2

DDR is summed over all three vertex types (random point at the far end of
either leg, or at the vertex). Each measures the two-point function of a
different side, and all three are needed to remove the disconnected part.

## Cost

With n_D and n_R the typical numbers of data and random points within rmax of a
vertex:

| step | operations |
|---|---|
| neighbour search | (N_D + N_R) N_D + N_D N_R |
| DDD pairs | N_D n_D² / 2 |
| DDR pairs | N_D n_D n_R + N_R n_D² / 2 |

Cost therefore rises steeply with rmax (the pair steps scale as rmax^6). Work
is split into short kernel launches (`--batch`); lower it if the driver
watchdog kills the program.

DDR carries the shot noise of your random catalogue while DRR and RRR do not.
Check that the result is stable as you increase N_R.

## 2PCF

`pzc2 parameter_2pcf.ini` computes the isotropic 2PCF ξ(r) of a periodic box with the
Landy-Szalay estimator, in linear radial bins of [rmin, rmax) with rmax <= box/2. It reads the
same catalogues and uses the same radial binning as `pzc` (minimum-image distance, separation 0
excluded), and the same `parameter.ini` conventions: `name = value` lines, overridden by
`--name value` flags. The commented template is `parameter_2pcf.ini`.

Counts. DD and RR count every unordered pair once, DR every (data, random) pair. With
pairs_DD = N_D(N_D-1)/2, pairs_DR = N_D N_R and pairs_RR = N_R(N_R-1)/2, and dd, dr, rr the
counts divided by those:

    ξ = (dd - 2 dr + rr) / rr

The output has fixed-width columns `r_lo r_hi DD DR RR RR_exact xi`. `RR_exact` is the exact
expectation for N_R random points in a periodic box, pairs_RR times the shell volume over the
box volume; it is exact for rmax <= box/2 because the sphere then stays inside the
minimum-image cube. Comparing it with the counted `RR` checks the randoms.

`rr = count` (default) counts RR from the randoms. Its cost grows as N_R^2, so for a large random
catalogue `rr = analytic` uses `RR_exact` instead and skips that count; the RR column then reads
`nan`. All distances are tested in double precision, with no approximation.
