// Pair counting interface for the 2PCF, implemented in pairs_impl.hpp.
#pragma once

#include <cstdint>
#include <vector>

#include "core.hpp"

namespace zeta {

// Pairs per radial bin. DD: data-data, each unordered pair once. DR: every (data, random)
// pair. (RR is not counted: the exact RR of a periodic box is analytic.)
struct PairCounts {
    std::vector<uint64_t> dd, dr;
};

// Radial bins as in the 3PCF: b.nr linear bins in [b.rmin, b.rmax), minimum-image distance,
// distance 0 excluded. `batch` is the approximate number of distance tests per kernel launch.
PairCounts count_pairs(const Binning& b, const std::vector<Vec3>& data,
                       const std::vector<Vec3>& randoms, uint64_t batch);

}  // namespace zeta
