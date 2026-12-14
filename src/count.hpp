// Triplet counting interface and the splitting of the work into short batches.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "core.hpp"

namespace zeta {

// Histogram of (vertex, unordered leg pair) over all unordered triplets.
//   third == nullptr : DDD, all i > j > k of `data`
//   otherwise        : DDR, all data pairs i > j with every point of `third`
// `batch` is the approximate number of triplets per kernel launch.
std::vector<uint64_t> count_triplets(const Binning& binning, const std::vector<Vec3>& data,
                                     const std::vector<Vec3>* third, uint64_t batch,
                                     const char* label);

// Calls launch(first_pair, n_pairs, k0, k1) so that the launches cover every
// (pair, third point) combination exactly once. Short launches avoid the
// display-driver watchdog; the third-point range is split too so that large
// random catalogues still give enough threads to fill the GPU.
template <class Launch>
void for_each_batch(uint64_t ndata, uint64_t nthird, bool same, uint64_t batch, Launch launch) {
    constexpr uint64_t kTargetThreads = 1u << 16;
    const uint64_t npairs = ndata * (ndata - 1) / 2;
    const uint64_t kchunk = std::max<uint64_t>(1, std::min(nthird, batch / kTargetThreads));
    const uint64_t pchunk = std::max<uint64_t>(1, std::min<uint64_t>(batch / kchunk, 1u << 30));

    for (uint64_t p0 = 0; p0 < npairs; p0 += pchunk) {
        const uint64_t n = std::min(pchunk, npairs - p0);
        uint64_t kmax = nthird;
        if (same) {  // no pair in this batch needs k beyond its largest j
            size_t i, j;
            unrank_pair(p0 + n - 1, i, j);
            kmax = i - 1;
        }
        for (uint64_t k0 = 0; k0 < kmax; k0 += kchunk) {
            launch(p0, n, k0, std::min(k0 + kchunk, kmax));
        }
    }
}

}  // namespace zeta
