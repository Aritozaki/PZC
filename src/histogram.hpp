// Counter histogram with several copies to limit atomic contention. Include after the device
// layer, which provides Array<T>.
#pragma once

#include <cstdint>
#include <vector>

namespace zeta {

constexpr int kMaxCopies = 64;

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

}  // namespace zeta
