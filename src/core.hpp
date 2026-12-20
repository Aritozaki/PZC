// Geometry and binning shared by the GPU build and the CPU test build.
#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define ZETA_HD __host__ __device__
#else
#define ZETA_HD
#endif

namespace zeta {

// Keeps Binning below the 4 KB limit on CUDA kernel parameters.
constexpr int kMaxPhiBins = 360;

struct Vec3 {
    double x, y, z;
};

// The part of the binning the pair step needs: radial shape index and the cosines of the
// phi edges. Templated on the precision of the edges so that single-precision runs keep
// the kernel parameters small.
template <class Real>
struct PairBinning {
    int nr;
    int nphi;
    bool isosceles;                    // keep only configurations with b1 == b2
    Real cos_edge[kMaxPhiBins + 1];    // cos(p * pi / nphi), decreasing from 1 to -1

    // Number of (r1 bin, r2 bin) shapes with b1 <= b2.
    ZETA_HD int nshapes() const { return isosceles ? nr : nr * (nr + 1) / 2; }
    ZETA_HD int nbins() const { return nshapes() * nphi; }
    // Requires b1 <= b2 (and b1 == b2 in isosceles mode).
    ZETA_HD int shape_index(int b1, int b2) const {
        return isosceles ? b1 : b1 * nr - b1 * (b1 - 1) / 2 + (b2 - b1);
    }
};

// The full binning. The neighbour search and the radial binning always use these
// double-precision values.
struct Binning : PairBinning<double> {
    double box;
    double rmin, rmax;
    double inv_dr;
};

template <class Real>
inline PairBinning<Real> pair_binning(const Binning& b) {
    PairBinning<Real> p{};
    p.nr = b.nr;
    p.nphi = b.nphi;
    p.isosceles = b.isosceles;
    for (int i = 0; i <= b.nphi; ++i) p.cos_edge[i] = static_cast<Real>(b.cos_edge[i]);
    return p;
}

// Minimum-image vector from a vertex to a neighbour.
struct Leg {
    double x, y, z, r;
    int bin;     // radial bin, -1 if outside [rmin, rmax) or of zero length
    int vertex;  // index of the owning vertex within the current group
};

// What the pair step reads in single precision: the unit vector of the leg.
struct LegF {
    float x, y, z;
    int bin;
    int vertex;
};

ZETA_HD inline Leg make_leg(const Binning& b, const Vec3& from, const Vec3& to) {
    Leg l;
    l.x = to.x - from.x;
    l.y = to.y - from.y;
    l.z = to.z - from.z;
    l.x -= b.box * nearbyint(l.x / b.box);
    l.y -= b.box * nearbyint(l.y / b.box);
    l.z -= b.box * nearbyint(l.z / b.box);
    l.r = sqrt(l.x * l.x + l.y * l.y + l.z * l.z);
    l.bin = -1;
    l.vertex = 0;
    if (l.r >= b.rmin && l.r < b.rmax && l.r > 0.0) {
        const int i = static_cast<int>((l.r - b.rmin) * b.inv_dr);
        l.bin = i < b.nr ? i : b.nr - 1;
    }
    return l;
}

// How a leg is stored and how the cosine of the angle between two stored legs is formed.
// Double: the full leg, cosine = u.v / (|u||v|).
// Single: the unit vector, computed in double and rounded once; cosine = u.v.
ZETA_HD inline void store_leg(Leg& out, const Leg& l) { out = l; }
ZETA_HD inline void store_leg(LegF& out, const Leg& l) {
    out.x = static_cast<float>(l.x / l.r);
    out.y = static_cast<float>(l.y / l.r);
    out.z = static_cast<float>(l.z / l.r);
    out.bin = l.bin;
    out.vertex = l.vertex;
}
ZETA_HD inline double cosine(const Leg& u, const Leg& v) {
    return (u.x * v.x + u.y * v.y + u.z * v.z) / (u.r * v.r);
}
ZETA_HD inline float cosine(const LegF& u, const LegF& v) {
    return u.x * v.x + u.y * v.y + u.z * v.z;
}

// Bin p holds cos_edge[p+1] < mu <= cos_edge[p]; the end bins absorb rounding.
template <class Real>
ZETA_HD inline int phi_bin(const PairBinning<Real>& b, Real mu) {
    int lo = 0, hi = b.nphi;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (mu <= b.cos_edge[mid]) lo = mid;
        else hi = mid;
    }
    return lo;
}

// Step 1: number of neighbours of one vertex in points[k0, k1), per radial bin.
ZETA_HD inline void count_neighbours(const Binning& b, const Vec3& vertex, const Vec3* points,
                                     uint64_t k0, uint64_t k1, uint32_t* count) {
    for (uint64_t k = k0; k < k1; ++k) {
        const Leg l = make_leg(b, vertex, points[k]);
        if (l.bin >= 0) ++count[l.bin];
    }
}

// Step 2: store those neighbours, grouped by radial bin. cursor[bin] is the
// next free slot of this vertex's bin.
template <class LegT>
ZETA_HD inline void fill_neighbours(const Binning& b, const Vec3& vertex, int id,
                                    const Vec3* points, uint64_t k0, uint64_t k1,
                                    uint64_t* cursor, LegT* legs) {
    for (uint64_t k = k0; k < k1; ++k) {
        Leg l = make_leg(b, vertex, points[k]);
        if (l.bin < 0) continue;
        l.vertex = id;
        store_leg(legs[cursor[l.bin]++], l);
    }
}

// Step 3: pair leg a[s] with legs of the same vertex in `other`.
//   same == true  : `other` is `a`; only later legs, so each pair appears once
//   same == false : every leg of the other catalogue
// start[vertex * nr + bin] is the first leg of that vertex and bin. Legs are
// ordered by bin, so isosceles mode only has to visit one bin.
template <class LegT, class Real, class Accumulate>
ZETA_HD inline void pair_leg(const PairBinning<Real>& b, const LegT* a, uint64_t s,
                             const LegT* other, const uint64_t* start, bool same,
                             Accumulate& acc) {
    const LegT u = a[s];
    const uint64_t first = static_cast<uint64_t>(u.vertex) * b.nr + (b.isosceles ? u.bin : 0);
    const uint64_t last = first + (b.isosceles ? 1 : b.nr);
    const uint64_t end = start[last];
    for (uint64_t t = same ? s + 1 : start[first]; t < end; ++t) {
        const LegT v = other[t];
        const int b1 = u.bin < v.bin ? u.bin : v.bin;
        const int b2 = u.bin < v.bin ? v.bin : u.bin;
        acc(b.shape_index(b1, b2) * b.nphi + phi_bin(b, cosine(u, v)));
    }
}

}  // namespace zeta
