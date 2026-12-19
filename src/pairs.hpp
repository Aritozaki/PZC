// Pair counting interface for the 2PCF, implemented in pairs_impl.hpp.
#pragma once

#include <cstdint>
#include <vector>

#include "core.hpp"

namespace zeta {

// Unordered pairs per radial bin. DD: data-data, RR: random-random, each pair once.
// DR: every (data, random) pair.
struct PairCounts {
    std::vector<uint64_t> dd, dr, rr;  // rr stays empty when it was not counted
};

// Radial bins as in the 3PCF: b.nr linear bins in [b.rmin, b.rmax), minimum-image distance,
// distance 0 excluded. `batch` is the approximate number of distance tests per kernel launch.
PairCounts count_pairs(const Binning& b, const std::vector<Vec3>& data,
                       const std::vector<Vec3>& randoms, bool count_rr, uint64_t batch);

}  // namespace zeta
