// Triplet counting interface, implemented in count_impl.hpp.
#pragma once

#include <cstdint>
#include <vector>

#include "core.hpp"

namespace zeta {

// Histograms of (vertex, unordered leg pair) over all unordered triplets.
struct Counts {
    std::vector<uint64_t> ddd;
    std::vector<uint64_t> ddr;  // summed over the three vertex types
};

// `batch` is the approximate number of operations per kernel launch.
Counts count_triplets(const Binning& binning, const std::vector<Vec3>& data,
                      const std::vector<Vec3>& randoms, uint64_t batch);

}  // namespace zeta
