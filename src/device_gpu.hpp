// CUDA device layer: Array<T>, increment(counter) and parallel_for(n, f), shared by the
// 3PCF and 2PCF programs.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "core.hpp"

namespace zeta {

inline void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

// Zero-initialised or copied-from-host device memory.
template <class T>
class Array {
public:
    explicit Array(size_t n) : n_(n) {
        check(cudaMalloc(&ptr_, bytes()), "cudaMalloc");
        check(cudaMemset(ptr_, 0, bytes()), "cudaMemset");
    }
    explicit Array(const std::vector<T>& host) : n_(host.size()) {
        check(cudaMalloc(&ptr_, bytes()), "cudaMalloc");
        check(cudaMemcpy(ptr_, host.data(), bytes(), cudaMemcpyHostToDevice), "copy to GPU");
    }
    Array(Array&& o) noexcept : ptr_(o.ptr_), n_(o.n_) { o.ptr_ = nullptr; }
    Array(const Array&) = delete;
    Array& operator=(const Array&) = delete;
    ~Array() { cudaFree(ptr_); }

    T* data() const { return ptr_; }
    std::vector<T> to_host() const {
        std::vector<T> host(n_);
        check(cudaMemcpy(host.data(), ptr_, bytes(), cudaMemcpyDeviceToHost), "copy from GPU");
        return host;
    }

private:
    size_t bytes() const { return n_ * sizeof(T); }
    T* ptr_ = nullptr;
    size_t n_;
};

__host__ __device__ inline void increment(unsigned long long* counter) {
#ifdef __CUDA_ARCH__
    atomicAdd(counter, 1ULL);
#else
    ++*counter;
#endif
}

template <class Function>
__global__ void run_kernel(const Function f, uint64_t n) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) f(i);
}

// Runs f(i) for i in [0, n), one thread each.
template <class Function>
void parallel_for(uint64_t n, const Function& f) {
    constexpr unsigned kBlock = 256;
    if (n == 0) return;
    run_kernel<Function><<<static_cast<unsigned>((n + kBlock - 1) / kBlock), kBlock>>>(f, n);
    check(cudaGetLastError(), "kernel launch");
    check(cudaDeviceSynchronize(), "kernel");
}

}  // namespace zeta
