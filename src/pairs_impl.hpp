// Brute-force pair counting for the 2PCF. The including file supplies the device layer:
// Array<T>, parallel_for(n, f) and increment(counter). Every distance is tested.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>

#include "histogram.hpp"
#include "pairs.hpp"

namespace zeta {

// Unit u of a launch: vertex v = u / slices tested against the slice u % slices of the other
// catalogue, so that a few vertices still keep the whole GPU busy.
struct PairCountStep {
    Binning b;
    const Vec3 *vertex, *other;
    uint64_t nother, slices, first_unit;
    bool same;  // vertex and other are the same catalogue: count each pair once (k > v)
    unsigned long long* hist;
    int copies;
    ZETA_HD void operator()(uint64_t i) const {
        const uint64_t u = first_unit + i, v = u / slices, s = u % slices;
        uint64_t k0 = nother * s / slices;
        const uint64_t k1 = nother * (s + 1) / slices;
        if (same && k0 < v + 1) k0 = v + 1;
        unsigned long long* h = hist + ((u / 256) % copies) * b.nr;
        for (uint64_t k = k0; k < k1; ++k) {
            const Leg l = make_leg(b, vertex[v], other[k]);
            if (l.bin >= 0) increment(h + l.bin);
        }
    }
};

// CUDA kernel parameters are limited to 4 KB on older toolkits.
static_assert(sizeof(PairCountStep) < 4000, "kernel parameters too large");

inline std::vector<uint64_t> count_one(const Binning& b, const Array<Vec3>& vertex, uint64_t nv,
                                       const Array<Vec3>& other, uint64_t nother, bool same,
                                       uint64_t batch, const char* name) {
    constexpr uint64_t kTargetThreads = 1u << 18;
    const int copies = static_cast<int>(std::max<size_t>(
        1, std::min<size_t>(kMaxCopies, (size_t(128) << 20) / (b.nr * sizeof(uint64_t)))));
    Histogram hist(copies, b.nr);
    const uint64_t slices = std::max<uint64_t>(1, std::min(nother, (kTargetThreads + nv - 1) / nv));
    const uint64_t units = nv * slices;
    const uint64_t per_unit = nother / slices + 1;  // distance tests per unit
    const uint64_t chunk = std::max<uint64_t>(1, batch / per_unit);
    for (uint64_t u0 = 0; u0 < units; u0 += chunk) {
        parallel_for(std::min(chunk, units - u0),
                     PairCountStep{b, vertex.data(), other.data(), nother, slices, u0, same,
                                   hist.data.data(), copies});
        std::fprintf(stderr, "\r%s: %5.1f%%", name, 100.0 * std::min(u0 + chunk, units) / units);
    }
    std::fprintf(stderr, "\n");
    return hist.total();
}

PairCounts count_pairs(const Binning& b, const std::vector<Vec3>& data,
                       const std::vector<Vec3>& randoms, bool count_rr, uint64_t batch) {
    using Clock = std::chrono::steady_clock;
    auto since = [](Clock::time_point t) {
        return std::chrono::duration<double>(Clock::now() - t).count();
    };
    const Array<Vec3> d(data), r(randoms);
    PairCounts out;
    auto t = Clock::now();
    out.dd = count_one(b, d, data.size(), d, data.size(), true, batch, "DD");
    const double t_dd = since(t);
    t = Clock::now();
    out.dr = count_one(b, d, data.size(), r, randoms.size(), false, batch, "DR");
    const double t_dr = since(t);
    t = Clock::now();
    if (count_rr) out.rr = count_one(b, r, randoms.size(), r, randoms.size(), true, batch, "RR");
    const double t_rr = since(t);
    std::fprintf(stderr, "time [s]   DD %.1f   DR %.1f   RR %.1f\n", t_dd, t_dr, t_rr);
    return out;
}

}  // namespace zeta
