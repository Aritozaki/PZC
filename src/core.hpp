// Geometry and binning shared by the GPU kernel and the CPU reference build.
#pragma once

#include <cmath>
#include <cstddef>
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

struct Binning {
    double box;
    double rmin, rmax;
    double inv_dr;
    int nr;
    int nphi;
    bool isosceles;                     // keep only configurations with b1 == b2
    double cos_edge[kMaxPhiBins + 1];   // cos(p * pi / nphi), decreasing from 1 to -1

    // Number of (r1 bin, r2 bin) shapes with b1 <= b2.
    ZETA_HD int nshapes() const { return isosceles ? nr : nr * (nr + 1) / 2; }
    ZETA_HD int nbins() const { return nshapes() * nphi; }
    // Requires b1 <= b2 (and b1 == b2 in isosceles mode).
    ZETA_HD int shape_index(int b1, int b2) const {
        return isosceles ? b1 : b1 * nr - b1 * (b1 - 1) / 2 + (b2 - b1);
    }
};

// Minimum-image separation vector between two points and its radial bin.
struct Leg {
    double x, y, z, r;
    int bin;  // -1 if outside [rmin, rmax) or of zero length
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
    if (l.r >= b.rmin && l.r < b.rmax && l.r > 0.0) {
        const int i = static_cast<int>((l.r - b.rmin) * b.inv_dr);
        l.bin = i < b.nr ? i : b.nr - 1;
    }
    return l;
}

// Bin p holds cos_edge[p+1] < mu <= cos_edge[p]; the end bins absorb rounding.
ZETA_HD inline int phi_bin(const Binning& b, double mu) {
    int lo = 0, hi = b.nphi;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (mu <= b.cos_edge[mid]) lo = mid;
        else hi = mid;
    }
    return lo;
}

// One vertex of a triangle with its two legs u and v. `sign` fixes the
// orientation of the stored vectors so both point away from the vertex.
// The radial bins are sorted, so each vertex is counted exactly once,
// including the isosceles case b1 == b2.
template <class Accumulate>
ZETA_HD inline void add_vertex(const Binning& b, const Leg& u, const Leg& v,
                               double sign, Accumulate& acc) {
    if (u.bin < 0 || v.bin < 0) return;
    const int b1 = u.bin < v.bin ? u.bin : v.bin;
    const int b2 = u.bin < v.bin ? v.bin : u.bin;
    if (b.isosceles && b1 != b2) return;
    const double mu = sign * (u.x * v.x + u.y * v.y + u.z * v.z) / (u.r * v.r);
    acc(b.shape_index(b1, b2) * b.nphi + phi_bin(b, mu));
}

// Index of the unordered pair (i, j), i > j, is p = i(i-1)/2 + j.
ZETA_HD inline void unrank_pair(uint64_t p, size_t& i, size_t& j) {
    uint64_t a = static_cast<uint64_t>((1.0 + sqrt(1.0 + 8.0 * static_cast<double>(p))) / 2.0);
    while (a * (a - 1) / 2 > p) --a;
    while (a * (a + 1) / 2 <= p) ++a;
    i = a;
    j = p - a * (a - 1) / 2;
}

// Work of one thread: pair number p of `data`, third points k in [k0, k1).
//   same == true  : third is `data` itself, restricted to k < j  (DDD, i > j > k)
//   same == false : third is the random catalogue                (DDR, i > j, all k)
// Every triplet adds its three vertices.
template <class Accumulate>
ZETA_HD inline void process_pair(const Binning& b, const Vec3* data, const Vec3* third,
                                 bool same, uint64_t p, size_t k0, size_t k1,
                                 Accumulate& acc) {
    size_t i, j;
    unrank_pair(p, i, j);
    if (same && k1 > j) k1 = j;
    if (k0 >= k1) return;

    const Leg ij = make_leg(b, data[i], data[j]);
    for (size_t k = k0; k < k1; ++k) {
        const Leg ik = make_leg(b, data[i], third[k]);
        // A vertex needs two sides in range, so two misses rule out all three.
        if (ij.bin < 0 && ik.bin < 0) continue;
        const Leg jk = make_leg(b, data[j], third[k]);
        add_vertex(b, ij, ik, +1.0, acc);  // vertex i: ( ij,  ik)
        add_vertex(b, ij, jk, -1.0, acc);  // vertex j: (-ij,  jk)
        add_vertex(b, ik, jk, +1.0, acc);  // vertex k: (-ik, -jk)
    }
}

}  // namespace zeta
