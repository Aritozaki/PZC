// Serial stand-in for count_gpu.cu, used only by the tests. It runs the same
// per-thread function and the same batching as the GPU build.
#include "count.hpp"

namespace zeta {

std::vector<uint64_t> count_triplets(const Binning& binning, const std::vector<Vec3>& data,
                                     const std::vector<Vec3>* third, uint64_t batch,
                                     const char*) {
    const bool same = third == nullptr;
    const Vec3* c = same ? data.data() : third->data();
    const size_t nc = same ? data.size() : third->size();
    std::vector<uint64_t> hist(binning.nbins(), 0);
    auto acc = [&](int bin) { ++hist[bin]; };
    for_each_batch(data.size(), nc, same, batch,
                   [&](uint64_t p0, uint64_t n, uint64_t k0, uint64_t k1) {
        for (uint64_t p = p0; p < p0 + n; ++p) {
            process_pair(binning, data.data(), c, same, p, k0, k1, acc);
        }
    });
    return hist;
}

}  // namespace zeta
