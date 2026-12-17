// Brute-force counting, vertex by vertex. The including file supplies the
// device layer: Array<T>, parallel_for(n, f) and increment(counter).
//
// For each vertex: test every point of the catalogue, keep those within
// [rmin, rmax), then pair the kept legs. Nothing is approximated.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>

#include "count.hpp"

namespace zeta {

constexpr uint64_t kVertexBlock = 1u << 15;
constexpr uint64_t kMaxLegs = 1u << 22;  // per neighbour list, about 170 MB
constexpr int kMaxCopies = 64;

struct CountStep {
    Binning b;
    const Vec3 *vertex, *point;
    uint64_t k0, k1;
    uint32_t* count;
    ZETA_HD void operator()(uint64_t v) const {
        count_neighbours(b, vertex[v], point, k0, k1, count + v * b.nr);
    }
};

struct FillStep {
    Binning b;
    const Vec3 *vertex, *point;
    uint64_t k0, k1;
    uint64_t* cursor;
    Leg* leg;
    ZETA_HD void operator()(uint64_t v) const {
        fill_neighbours(b, vertex[v], static_cast<int>(v), point, k0, k1, cursor + v * b.nr, leg);
    }
};

struct Accumulate {
    unsigned long long* hist;
    ZETA_HD void operator()(int bin) { increment(hist + bin); }
};

struct PairStep {
    Binning b;
    const Leg *a, *other;
    const uint64_t* start;
    uint64_t s0;
    bool same;
    unsigned long long* hist;
    int copies;
    ZETA_HD void operator()(uint64_t i) const {
        // Blocks of threads use different histogram copies to limit contention.
        Accumulate acc{hist + ((i / 256) % copies) * b.nbins()};
        pair_leg(b, a, s0 + i, other, start, same, acc);
    }
};

struct Histogram {
    int copies, nbins;
    Array<unsigned long long> data;
    Histogram(int copies_, int nbins_)
        : copies(copies_), nbins(nbins_), data(static_cast<size_t>(copies_) * nbins_) {}
    std::vector<uint64_t> total() const {
        const std::vector<unsigned long long> all = data.to_host();
        std::vector<uint64_t> sum(nbins, 0);
        for (size_t n = 0; n < all.size(); ++n) sum[n % nbins] += all[n];
        return sum;
    }
};

// Neighbour lists of a group of vertices.
struct Lists {
    std::vector<uint64_t> host_start;  // one entry per (vertex, bin), plus the end
    Array<uint64_t> start;
    Array<Leg> leg;
    uint64_t size() const { return host_start.back(); }
};

inline std::vector<uint32_t> count_lists(const Binning& b, const Vec3* vertex, uint64_t nv,
                                         const Vec3* point, uint64_t npoint, uint64_t batch) {
    Array<uint32_t> count(nv * b.nr);
    const uint64_t chunk = std::max<uint64_t>(1, batch / nv);
    for (uint64_t k0 = 0; k0 < npoint; k0 += chunk) {
        parallel_for(nv, CountStep{b, vertex, point, k0, std::min(k0 + chunk, npoint), count.data()});
    }
    return count.to_host();
}

inline std::vector<uint64_t> list_starts(const uint32_t* count, uint64_t n) {
    std::vector<uint64_t> start(n + 1, 0);
    for (uint64_t i = 0; i < n; ++i) start[i + 1] = start[i] + count[i];
    return start;
}

inline Lists build_lists(const Binning& b, const Vec3* vertex, uint64_t nv, const Vec3* point,
                         uint64_t npoint, const uint32_t* count, uint64_t batch) {
    const std::vector<uint64_t> start = list_starts(count, nv * b.nr);
    Lists lists{start, Array<uint64_t>(start), Array<Leg>(start.back())};
    Array<uint64_t> cursor(start);
    const uint64_t chunk = std::max<uint64_t>(1, batch / nv);
    for (uint64_t k0 = 0; k0 < npoint; k0 += chunk) {
        parallel_for(nv, FillStep{b, vertex, point, k0, std::min(k0 + chunk, npoint),
                                  cursor.data(), lists.leg.data()});
    }
    return lists;
}

inline void add_pairs(const Binning& b, const Lists& a, const Lists& other, bool same,
                      Histogram& hist, uint64_t batch) {
    uint64_t longest = 1;
    for (size_t n = 0; n + 1 < other.host_start.size(); n += b.nr) {
        longest = std::max(longest, other.host_start[n + b.nr] - other.host_start[n]);
    }
    const uint64_t chunk = std::max<uint64_t>(1, batch / longest);
    for (uint64_t s0 = 0; s0 < a.size(); s0 += chunk) {
        parallel_for(std::min(chunk, a.size() - s0),
                     PairStep{b, a.leg.data(), other.leg.data(), other.start.data(), s0, same,
                              hist.data.data(), hist.copies});
    }
}

// End of the largest group starting at v0 whose lists hold at most max_legs.
inline uint64_t group_end(const std::vector<uint32_t>& first, const std::vector<uint32_t>& second,
                          int nr, uint64_t v0, uint64_t nv, uint64_t max_legs) {
    uint64_t n1 = 0, n2 = 0, v = v0;
    for (; v < nv; ++v) {
        for (int bin = 0; bin < nr; ++bin) {
            n1 += first[v * nr + bin];
            if (!second.empty()) n2 += second[v * nr + bin];
        }
        if (v > v0 && (n1 > max_legs || n2 > max_legs)) break;
    }
    return v;
}

Counts count_triplets(const Binning& b, const std::vector<Vec3>& data,
                      const std::vector<Vec3>& randoms, uint64_t batch) {
    const int copies = static_cast<int>(std::max<size_t>(
        1, std::min<size_t>(kMaxCopies, (size_t(128) << 20) / (b.nbins() * sizeof(uint64_t)))));
    Histogram ddd(copies, b.nbins()), ddr(copies, b.nbins());
    const Array<Vec3> d(data), r(randoms);
    const uint64_t block = std::max<uint64_t>(1, std::min(kVertexBlock, batch));
    const uint64_t max_legs = std::min(kMaxLegs, batch);
    // Host wall-clock time per phase. Every kernel launch is synchronised, so this
    // is also the GPU time. [pass][0] = neighbour lists, [pass][1] = pair counting.
    double seconds[2][2] = {{0, 0}, {0, 0}};
    using Clock = std::chrono::steady_clock;
    auto since = [](Clock::time_point t) {
        return std::chrono::duration<double>(Clock::now() - t).count();
    };

    // Pass 0 puts data points at the vertex, pass 1 random points.
    for (int pass = 0; pass < 2; ++pass) {
        const Array<Vec3>& vertices = pass == 0 ? d : r;
        const uint64_t nvertex = pass == 0 ? data.size() : randoms.size();
        for (uint64_t v0 = 0; v0 < nvertex; v0 += block) {
            const uint64_t nv = std::min(block, nvertex - v0);
            const Vec3* vertex = vertices.data() + v0;
            auto t0 = Clock::now();
            const auto near_d = count_lists(b, vertex, nv, d.data(), data.size(), batch);
            std::vector<uint32_t> near_r;
            if (pass == 0) near_r = count_lists(b, vertex, nv, r.data(), randoms.size(), batch);
            seconds[pass][0] += since(t0);

            for (uint64_t g0 = 0; g0 < nv;) {
                const uint64_t g1 = group_end(near_d, near_r, b.nr, g0, nv, max_legs);
                t0 = Clock::now();
                const Lists ld = build_lists(b, vertex + g0, g1 - g0, d.data(), data.size(),
                                             near_d.data() + g0 * b.nr, batch);
                if (pass == 0) {
                    const Lists lr = build_lists(b, vertex + g0, g1 - g0, r.data(), randoms.size(),
                                                 near_r.data() + g0 * b.nr, batch);
                    seconds[pass][0] += since(t0);
                    t0 = Clock::now();
                    add_pairs(b, ld, ld, true, ddd, batch);    // D vertex, D-D legs
                    add_pairs(b, ld, lr, false, ddr, batch);   // D vertex, D-R legs
                } else {
                    seconds[pass][0] += since(t0);
                    t0 = Clock::now();
                    add_pairs(b, ld, ld, true, ddr, batch);    // R vertex, D-D legs
                }
                seconds[pass][1] += since(t0);
                g0 = g1;
                // The data vertices are few but each one carries far more pair work than a
                // random vertex, so progress is reported separately for each pass.
                std::fprintf(stderr, "\r%s vertices: %5.1f%%", pass == 0 ? "data  " : "random",
                             100.0 * (v0 + g0) / nvertex);
            }
        }
        std::fprintf(stderr, "\n");
    }
    std::fprintf(stderr, "time [s]        neighbour lists   pair counting\n");
    std::fprintf(stderr, "data vertices   %15.1f %15.1f\n", seconds[0][0], seconds[0][1]);
    std::fprintf(stderr, "random vertices %15.1f %15.1f\n", seconds[1][0], seconds[1][1]);
    return Counts{ddd.total(), ddr.total()};
}

}  // namespace zeta
