# PZC

Brute-force connected three-point correlation function ζ(r1, r2, φ) and two-point correlation
function ξ(r) of periodic cubic boxes, on the GPU (CUDA). Pairs and triplets that involve the
data (DDD, DDR, DD, DR) are counted exactly from the catalogues. Terms made of randoms only
(RRR, DRR, RR) are analytic.

| command | computes | template |
|---|---|---|
| `pzc` | connected 3PCF ζ(r1, r2, φ) | `parameter.ini` |
| `pzc2` | 2PCF ξ(r), Landy-Szalay | `parameter_2pcf.ini` |

## Build and install

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build -j
ctest --test-dir build --output-on-failure      # needs numpy
cmake --install build --prefix ~/.local         # installs pzc, pzc2 and the templates
export PATH="$HOME/.local/bin:$PATH"            # once; add to ~/.bashrc
```

Set `CMAKE_CUDA_ARCHITECTURES` for your GPU (86 is the RTX 30 series). If nvcc rejects your
compiler, add `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-10`. `-DZETA_BUILD_GPU=OFF` builds the
CPU test binaries only. The templates are installed in `~/.local/share/pzc/`.

## Use

```bash
cp ~/.local/share/pzc/parameter.ini .          # edit, then:
pzc parameter.ini

cp ~/.local/share/pzc/parameter_2pcf.ini .     # edit, then:
pzc2 parameter_2pcf.ini
```

Catalogues are text files with x, y, z in the first three columns; `#` starts a comment line.
Every parameter can be overridden on the command line, for example
`pzc parameter.ini --rmax 120 --isosceles true`. Output tables have fixed-width, right-aligned
columns. `box` must be the side of the periodic box the catalogues fill; both programs warn when
a catalogue spans less than 80% of it.

### pzc parameters

| parameter | meaning |
|---|---|
| `data`, `randoms` | catalogue files |
| `output` | output table (default `zeta.txt`) |
| `box` | side of the periodic box |
| `rmin`, `rmax` | range of the legs r1 and r2; `rmax` ≤ box/2 |
| `nr` | linear radial bins |
| `nphi` | linear bins in φ, 0° to 180° |
| `isosceles` | `true` keeps only r1 bin = r2 bin |
| `precision` | `double` (default) or `single` |
| `batch` | approximate operations per GPU launch; lower it if the display driver's watchdog stops a run |

Columns: `r1_lo r1_hi r2_lo r2_hi phi_lo phi_hi DDD DDR DRR RRR zeta`.

### pzc2 parameters

`data`, `randoms`, `output` (default `xi.txt`), `box`, `rmin`, `rmax` (≤ box/2), `nr` and `batch`,
as above. Columns: `r_lo r_hi DD DR RR xi`, with `RR` the exact expectation.

## 3PCF method

**Configurations.** A configuration is a vertex with an unordered pair of legs, the
minimum-image vectors to two other points. r1 ≤ r2 are the leg lengths and φ is the angle
between them. Bins are linear: r in [rmin, rmax), φ in [0°, 180°]. Zero-length legs are ignored.

**Counting.** For every vertex (each data point, then each random point), all points are tested
and the legs with length in [rmin, rmax) are kept, grouped by radial bin. Two legs from the same
catalogue are paired as s < t. Each (vertex, unordered leg pair) therefore appears exactly once,
so a triplet enters once for every vertex whose two legs are in range: an equilateral triangle
counts three times, and the analytic terms follow the same convention. Only b1 ≤ b2 is written.
On the diagonal b1 = b2 (isosceles) the two leg orders are one entry. No tree, grid or binning
approximation is used.

**Analytic RRR and DRR.** Put a vertex at the origin with legs **a** and **b** to two points
uniform in the volume V. Since rmax ≤ L/2, the ball of radius rmax does not overlap its periodic
images. With the polar axis of **b** along **a**,

    d³a d³b = (4π a² da)(2π b² db sin φ dφ)

and the probability for an ordered leg pair in a bin is

    (V1/V)(V2/V)(cos φlo − cos φhi)/2,     Vn = 4π(r_hi³ − r_lo³)/3.

For unordered legs the probability per vertex is

    f(b1, b2, φ) = s V1 V2 (cos φlo − cos φhi) / (2V²),   s = 1 (b1 ≠ b2), 1/2 (b1 = b2)

so that

    RRR = N_R(N_R−1)(N_R−2) f
    DRR = 3 N_D N_R(N_R−1) f

The factor 3 counts the data point at each of the three vertex types; all three give the same
integral because the box is translation invariant, so DRR is exact for any data distribution.
This is the periodic-box method of Pearson & Samushia
([arXiv:1903.09715](https://arxiv.org/abs/1903.09715)), with the bins taken in φ instead of in
the third side r3, which makes the integral factorise.

**Estimator.**

    ddd = DDD / [N_D(N_D−1)(N_D−2)]
    ddr = DDR / [3 N_D(N_D−1) N_R]
    drr = rrr = f
    ζ = (ddd − 3 ddr + 3 drr − rrr) / rrr = (ddd − 3 ddr)/f + 2

DDR sums the three vertex types: the random point at the vertex or at the far end of either leg.

**Precision.** `double` is exact. `single` runs only the angle test in single precision: leg unit
vectors are computed in double, rounded to float, and cos φ is a dot product. The neighbour
search and radial binning stay in double, so the counts summed over φ for each (r1, r2) are
identical in both modes. Only a pair whose cos φ lies within about 1e-7 of a φ edge can fall in
the neighbouring φ bin. The header of the output table records the precision used.

**Cost.** With n_D and n_R the numbers of data and random points within rmax of a vertex, the
neighbour search takes (N_D + N_R) N_D + N_D N_R distance tests, and the pair steps
N_D n_D²/2 (DDD) and N_D n_D n_R + N_R n_D²/2 (DDR). The pair work rises as rmax⁶. DDR carries
the shot noise of the random catalogue, DRR and RRR do not, so check that ζ is stable as N_R grows.

## 2PCF method

DD counts every unordered data pair once and DR every (data, random) pair, by brute force in
double precision, with minimum-image distances and separation 0 excluded. For N_R random points
in a periodic box with rmax ≤ box/2 the expected RR in a shell is exact:

    RR = [N_R(N_R−1)/2] · 4π(r_hi³ − r_lo³) / (3 box³)

With pairs_DD = N_D(N_D−1)/2, pairs_DR = N_D N_R, pairs_RR = N_R(N_R−1)/2, and dd, dr, rr the
counts divided by those,

    ξ = (dd − 2 dr + rr) / rr
