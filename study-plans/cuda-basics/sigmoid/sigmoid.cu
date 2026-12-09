#include <cuda_runtime.h>
#include <stdint.h>

__global__ void sigmoid_vec4_kernel(const float* __restrict__ input,
                                    float* __restrict__ output,
                                    int N) {
    int stride = blockDim.x * gridDim.x;
    int vec_N = N / 4;

    const float4* in4 = reinterpret_cast<const float4*>(input);
    float4* out4 = reinterpret_cast<float4*>(output);

    for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < vec_N;
         idx += stride) {
        float4 v = in4[idx];
        v.x = 1.0f / (1.0f + __expf(-v.x));
        v.y = 1.0f / (1.0f + __expf(-v.y));
        v.z = 1.0f / (1.0f + __expf(-v.z));
        v.w = 1.0f / (1.0f + __expf(-v.w));
        out4[idx] = v;
    }

    int tail_start = vec_N * 4;
    for (int i = tail_start + blockIdx.x * blockDim.x + threadIdx.x;
         i < N;
         i += stride) {
        output[i] = 1.0f / (1.0f + __expf(-input[i]));
    }
}

__global__ void sigmoid_scalar_kernel(const float* __restrict__ input,
                                      float* __restrict__ output,
                                      int N) {
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < N;
         i += stride) {
        output[i] = 1.0f / (1.0f + __expf(-input[i]));
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    if (N <= 0 || input == nullptr || output == nullptr) return;

    uintptr_t addr_in = reinterpret_cast<uintptr_t>(input);
    uintptr_t addr_out = reinterpret_cast<uintptr_t>(output);
    bool aligned = ((addr_in & 15u) == 0) && ((addr_out & 15u) == 0);

    int threads = 256;

    if (aligned && N >= 4) {
        int blocks = (N + threads * 4 - 1) / (threads * 4);
        if (blocks < 1) blocks = 1;
        if (blocks > 1024) blocks = 1024;
        sigmoid_vec4_kernel<<<blocks, threads>>>(input, output, N);
    } else {
        int blocks = (N + threads - 1) / threads;
        if (blocks < 1) blocks = 1;
        if (blocks > 1024) blocks = 1024;
        sigmoid_scalar_kernel<<<blocks, threads>>>(input, output, N);
    }

    cudaDeviceSynchronize();
}