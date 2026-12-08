#include <cuda_runtime.h>
#include <cstdint>

namespace {

// Fast path when A, B, and C are all 16-byte aligned (standard for cudaMalloc).
// Uses a grid-stride loop over float4 vectors so any N is handled cleanly.
__global__ void vector_sub_float4_aligned(const float* __restrict__ A,
                                          const float* __restrict__ B,
                                          float* __restrict__ C,
                                          int N) {
    const int vecN = N / 4;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    const float4* A4 = reinterpret_cast<const float4*>(A);
    const float4* B4 = reinterpret_cast<const float4*>(B);
    float4* C4 = reinterpret_cast<float4*>(C);

    for (int i = tid; i < vecN; i += stride) {
        const float4 a = A4[i];
        const float4 b = B4[i];
        float4 c;
        c.x = a.x - b.x;
        c.y = a.y - b.y;
        c.z = a.z - b.z;
        c.w = a.w - b.w;
        C4[i] = c;
    }

    // Tail elements when N is not divisible by 4
    const int tail_start = vecN * 4;
    for (int idx = tail_start + tid; idx < N; idx += stride) {
        C[idx] = A[idx] - B[idx];
    }
}

// Fallback scalar grid-stride loop if pointers are not 16-byte aligned
// (e.g., sub-slices offset by an odd number of floats).
__global__ void vector_sub_scalar_strided(const float* __restrict__ A,
                                          const float* __restrict__ B,
                                          float* __restrict__ C,
                                          int N) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (int i = tid; i < N; i += stride) {
        C[i] = A[i] - B[i];
    }
}

inline bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 0xF) == 0;
}

}  // namespace

extern "C" void solve(const float* A, const float* B, float* C, int N) {
    if (N <= 0 || A == nullptr || B == nullptr || C == nullptr) {
        return;
    }

    constexpr int threads = 256;
    // Cap blocks to a sensible multiple of SMs via grid-stride loop;
    // for smaller N, launch just enough blocks to cover N.
    const int needed_blocks = (N + threads - 1) / threads;
    constexpr int max_blocks = 65536;
    const int blocks = needed_blocks < max_blocks ? needed_blocks : max_blocks;

    if (is_aligned_16(A) && is_aligned_16(B) && is_aligned_16(C)) {
        vector_sub_float4_aligned<<<blocks, threads>>>(A, B, C, N);
    } else {
        vector_sub_scalar_strided<<<blocks, threads>>>(A, B, C, N);
    }

    // Remove this if calling inside a multi-kernel stream/graph pipeline
    // where host synchronization should happen later.
    cudaDeviceSynchronize();
}