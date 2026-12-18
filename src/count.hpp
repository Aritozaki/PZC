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

// Precision of the angle test in the pair step. The neighbour search and the radial
// binning are always double precision, so the radial bins are identical in both modes.
// Single: a pair whose cos(phi) lies within about 1e-7 of a phi bin edge can land in the
// neighbouring phi bin.
enum class Precision { Double, Single };

// `batch` is the approximate number of operations per kernel launch.
Counts count_triplets(const Binning& binning, const std::vector<Vec3>& data,
                      const std::vector<Vec3>& randoms, uint64_t batch,
                      Precision precision = Precision::Double);

}  // namespace zeta
