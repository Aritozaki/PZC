// Serial device layer (Array, increment, parallel_for), used only by the tests. Everything
// except this file and device_gpu.hpp is shared with the GPU build.
#pragma once
#include <cstdint>
#include <vector>

#include "core.hpp"

namespace zeta {

template <class T>
class Array {
public:
    explicit Array(size_t n) : v_(n) {}
    explicit Array(const std::vector<T>& host) : v_(host) {}
    T* data() const { return const_cast<T*>(v_.data()); }
    std::vector<T> to_host() const { return v_; }

private:
    std::vector<T> v_;
};

inline void increment(unsigned long long* counter) { ++*counter; }

template <class Function>
void parallel_for(uint64_t n, const Function& f) {
    for (uint64_t i = 0; i < n; ++i) f(i);
}

}  // namespace zeta
