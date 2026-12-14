#include <cstdio>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include "count.hpp"

namespace zeta {
namespace {

constexpr int kBlockSize = 256;
constexpr size_t kMaxHistogramBytes = size_t(256) << 20;
constexpr int kMaxCopies = 64;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

template <class T>
struct DeviceBuffer {
    T* ptr = nullptr;
    explicit DeviceBuffer(size_t n) { check(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc"); }
    ~DeviceBuffer() { cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct AtomicAccumulate {
    unsigned long long* hist;
    __device__ void operator()(int bin) { atomicAdd(&hist[bin], 1ULL); }
};

// One thread per data pair. Blocks write to different histogram copies to
// reduce contention on the atomics.
__global__ void count_kernel(const Binning binning, const Vec3* data, const Vec3* third,
                             bool same, uint64_t first_pair, uint64_t n_pairs,
                             size_t k0, size_t k1, unsigned long long* hist, int n_copies) {
    const uint64_t t = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= n_pairs) return;
    AtomicAccumulate acc{hist + static_cast<size_t>(blockIdx.x % n_copies) * binning.nbins()};
    process_pair(binning, data, third, same, first_pair + t, k0, k1, acc);
}

}  // namespace

std::vector<uint64_t> count_triplets(const Binning& binning, const std::vector<Vec3>& data,
                                     const std::vector<Vec3>* third, uint64_t batch,
                                     const char* label) {
    const bool same = third == nullptr;
    const std::vector<Vec3>& c = same ? data : *third;
    const size_t nbins = binning.nbins();
    const int n_copies = static_cast<int>(std::max<size_t>(
        1, std::min<size_t>(kMaxCopies, kMaxHistogramBytes / (nbins * sizeof(uint64_t)))));

    DeviceBuffer<Vec3> d_data(data.size());
    check(cudaMemcpy(d_data.ptr, data.data(), data.size() * sizeof(Vec3), cudaMemcpyHostToDevice),
          "copy data");
    DeviceBuffer<Vec3> d_third(same ? 1 : c.size());
    if (!same) {
        check(cudaMemcpy(d_third.ptr, c.data(), c.size() * sizeof(Vec3), cudaMemcpyHostToDevice),
              "copy randoms");
    }
    DeviceBuffer<unsigned long long> d_hist(nbins * n_copies);
    check(cudaMemset(d_hist.ptr, 0, nbins * n_copies * sizeof(unsigned long long)), "clear");

    const uint64_t npairs = static_cast<uint64_t>(data.size()) * (data.size() - 1) / 2;
    int last_percent = -1;
    for_each_batch(data.size(), c.size(), same, batch,
                   [&](uint64_t p0, uint64_t n, uint64_t k0, uint64_t k1) {
        const unsigned blocks = static_cast<unsigned>((n + kBlockSize - 1) / kBlockSize);
        count_kernel<<<blocks, kBlockSize>>>(binning, d_data.ptr, same ? d_data.ptr : d_third.ptr,
                                             same, p0, n, k0, k1, d_hist.ptr, n_copies);
        check(cudaGetLastError(), "kernel launch");
        check(cudaDeviceSynchronize(), "kernel");
        const int percent = static_cast<int>(100.0 * (p0 + n) / npairs);
        if (percent != last_percent) {
            std::fprintf(stderr, "\r%s: %3d%% of data pairs", label, percent);
            last_percent = percent;
        }
    });
    std::fprintf(stderr, "\n");

    std::vector<unsigned long long> copies(nbins * n_copies);
    check(cudaMemcpy(copies.data(), d_hist.ptr, copies.size() * sizeof(unsigned long long),
                     cudaMemcpyDeviceToHost), "copy histogram");
    std::vector<uint64_t> hist(nbins, 0);
    for (size_t n = 0; n < copies.size(); ++n) hist[n % nbins] += copies[n];
    return hist;
}

}  // namespace zeta
