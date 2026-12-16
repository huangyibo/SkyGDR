#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// CUDA error checking

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                   \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

static constexpr int H100_SM_COUNT = 132;

// Benchmark parameters

static constexpr int WARMUP_ITERS = 5;
static constexpr int TIMED_ITERS  = 20;

// GpuTimer: thin RAII wrapper around CUDA events

class GpuTimer {
public:
    GpuTimer(cudaStream_t stream = 0) : stream_(stream) {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }
    ~GpuTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }

    void start() { CUDA_CHECK(cudaEventRecord(start_, stream_)); }
    void stop()  { CUDA_CHECK(cudaEventRecord(stop_,  stream_)); }

    // Returns elapsed time in milliseconds
    float elapsed_ms() {
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }

private:
    cudaEvent_t   start_, stop_;
    cudaStream_t  stream_;
};

static inline double compute_bandwidth_GBs(size_t bytes, float avg_ms) {
    // bytes transferred, average time in ms → GB/s
    return ((double)bytes / 1.0e9) / ((double)avg_ms / 1000.0);
}

static inline void print_gpu_info(int dev) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("GPU %d: %s\n", dev, prop.name);
    printf("  SMs: %d\n", prop.multiProcessorCount);
    printf("  Global Memory: %.1f GB, L2 Cache: %.1f MB\n",
           prop.totalGlobalMem / 1.0e9, prop.l2CacheSize / 1.0e6);
    printf("  Memory Bus Width: %d bits\n", prop.memoryBusWidth);
}
