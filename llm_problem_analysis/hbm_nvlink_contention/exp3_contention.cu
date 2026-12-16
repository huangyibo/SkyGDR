/*
 * GPUWeaver, APSys 2026, Section 3.1, Figure 3
 * GPU 0 runs a local read/write kernel while GPUs 0 and 1 exchange
 * peer copies on separate streams. The NVLink size is per direction.
 * The copies reuse the per-device buffers as both source and destination
 * to generate traffic. The payload has no defined value after the exchange.
 */

#include "common_utils.h"

// Stream through the local buffer once per kernel launch.
__global__ void kernel_hbm_stress(float4* __restrict__ data, size_t n4,
                                   int num_iters) {
    for (int iter = 0; iter < num_iters; iter++) {
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n4;
             i += gridDim.x * blockDim.x) {
            float4 val = data[i];
            val.x += 1.0f;
            val.y += 1.0f;
            val.z += 1.0f;
            val.w += 1.0f;
            data[i] = val;
        }
    }
}

// Measure isolated HBM baseline

static double measure_hbm_baseline(float4* d_buf, size_t n4, size_t buf_sz,
                                    int blocks, int threads, cudaStream_t stream) {
    GpuTimer timer(stream);

    for (int i = 0; i < WARMUP_ITERS; i++)
        kernel_hbm_stress<<<blocks, threads, 0, stream>>>(d_buf, n4, 1);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    timer.start();
    for (int i = 0; i < TIMED_ITERS; i++)
        kernel_hbm_stress<<<blocks, threads, 0, stream>>>(d_buf, n4, 1);
    timer.stop();
    float avg_ms = timer.elapsed_ms() / TIMED_ITERS;
    return compute_bandwidth_GBs(2 * buf_sz, avg_ms);  // read + write
}

// Measure isolated NVLink baseline (bidirectional)

static double measure_nvlink_bidi_baseline(void* d_a, int gpu_a, void* d_b, int gpu_b,
                                            size_t msg_sz,
                                            cudaStream_t stream_ab,
                                            cudaStream_t stream_ba) {
    // Warmup
    for (int i = 0; i < WARMUP_ITERS; i++) {
        CUDA_CHECK(cudaMemcpyPeerAsync(d_b, gpu_b, d_a, gpu_a, msg_sz, stream_ab));
        CUDA_CHECK(cudaMemcpyPeerAsync(d_a, gpu_a, d_b, gpu_b, msg_sz, stream_ba));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_ab));
    CUDA_CHECK(cudaStreamSynchronize(stream_ba));

    // Per-device events for accurate timing
    CUDA_CHECK(cudaSetDevice(gpu_a));
    cudaEvent_t start_a, stop_a;
    CUDA_CHECK(cudaEventCreate(&start_a));
    CUDA_CHECK(cudaEventCreate(&stop_a));
    CUDA_CHECK(cudaSetDevice(gpu_b));
    cudaEvent_t start_b, stop_b;
    CUDA_CHECK(cudaEventCreate(&start_b));
    CUDA_CHECK(cudaEventCreate(&stop_b));

    // Record starts
    CUDA_CHECK(cudaSetDevice(gpu_a));
    CUDA_CHECK(cudaEventRecord(start_a, stream_ab));
    CUDA_CHECK(cudaSetDevice(gpu_b));
    CUDA_CHECK(cudaEventRecord(start_b, stream_ba));

    for (int i = 0; i < TIMED_ITERS; i++) {
        CUDA_CHECK(cudaMemcpyPeerAsync(d_b, gpu_b, d_a, gpu_a, msg_sz, stream_ab));
        CUDA_CHECK(cudaMemcpyPeerAsync(d_a, gpu_a, d_b, gpu_b, msg_sz, stream_ba));
    }

    // Record stops
    CUDA_CHECK(cudaSetDevice(gpu_a));
    CUDA_CHECK(cudaEventRecord(stop_a, stream_ab));
    CUDA_CHECK(cudaSetDevice(gpu_b));
    CUDA_CHECK(cudaEventRecord(stop_b, stream_ba));

    CUDA_CHECK(cudaEventSynchronize(stop_a));
    CUDA_CHECK(cudaEventSynchronize(stop_b));

    float ms_a, ms_b;
    CUDA_CHECK(cudaSetDevice(gpu_a));
    CUDA_CHECK(cudaEventElapsedTime(&ms_a, start_a, stop_a));
    CUDA_CHECK(cudaSetDevice(gpu_b));
    CUDA_CHECK(cudaEventElapsedTime(&ms_b, start_b, stop_b));
    float total_ms = (ms_a > ms_b) ? ms_a : ms_b;
    float avg_ms = total_ms / TIMED_ITERS;

    CUDA_CHECK(cudaSetDevice(gpu_a));
    CUDA_CHECK(cudaEventDestroy(start_a));
    CUDA_CHECK(cudaEventDestroy(stop_a));
    CUDA_CHECK(cudaSetDevice(gpu_b));
    CUDA_CHECK(cudaEventDestroy(start_b));
    CUDA_CHECK(cudaEventDestroy(stop_b));

    // Total bidirectional bandwidth: 2 * msg_sz per iteration
    return compute_bandwidth_GBs(2 * msg_sz, avg_ms);
}

int main() {
    const int gpu_a = 0, gpu_b = 1;
    const int blocks  = H100_SM_COUNT;
    const int threads = 1024;

    constexpr size_t MiB = 1ULL << 20;
    constexpr size_t sizes[] = {128 * MiB, 256 * MiB, 512 * MiB,
                                1024 * MiB, 2048 * MiB, 4096 * MiB};
    constexpr size_t count = sizeof(sizes) / sizeof(sizes[0]);

    int devices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devices));
    if (devices < 2) {
        fprintf(stderr, "Two NVLink-connected GPUs are required.\n");
        return 1;
    }
    int ab = 0, ba = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&ab, gpu_a, gpu_b));
    CUDA_CHECK(cudaDeviceCanAccessPeer(&ba, gpu_b, gpu_a));
    if (!ab || !ba) {
        fprintf(stderr, "Both GPUs must support peer access to each other.\n");
        return 1;
    }
    CUDA_CHECK(cudaSetDevice(gpu_a));
    CUDA_CHECK(cudaDeviceEnablePeerAccess(gpu_b, 0));
    CUDA_CHECK(cudaSetDevice(gpu_b));
    CUDA_CHECK(cudaDeviceEnablePeerAccess(gpu_a, 0));

    print_gpu_info(gpu_a);
    print_gpu_info(gpu_b);
    printf("\n");

    // Create streams: compute on GPU A, copy A→B on GPU A, copy B→A on GPU B
    CUDA_CHECK(cudaSetDevice(gpu_a));
    cudaStream_t stream_compute, stream_copy_ab;
    CUDA_CHECK(cudaStreamCreate(&stream_compute));
    CUDA_CHECK(cudaStreamCreate(&stream_copy_ab));
    CUDA_CHECK(cudaSetDevice(gpu_b));
    cudaStream_t stream_copy_ba;
    CUDA_CHECK(cudaStreamCreate(&stream_copy_ba));

    // Open CSV
    FILE* csv = fopen("results/exp3_contention.csv", "w");
    if (!csv) {
        perror("results/exp3_contention.csv");
        return 1;
    }
    fprintf(csv, "hbm_buf_bytes,nvlink_buf_bytes,direction,"
                 "hbm_bw_isolated_GBs,nvlink_bw_isolated_GBs,"
                 "hbm_bw_contention_GBs,nvlink_bw_contention_GBs,"
                 "hbm_degradation_pct,nvlink_degradation_pct,total_bw_GBs\n");

    // Measure isolated HBM baselines
    printf("=== Measuring isolated HBM baselines ===\n");
    double hbm_baselines[count];
    for (size_t hi = 0; hi < count; hi++) {
        size_t hbm_sz = sizes[hi];
        CUDA_CHECK(cudaSetDevice(gpu_a));
        float4* d_hbm;
        CUDA_CHECK(cudaMalloc(&d_hbm, hbm_sz));
        CUDA_CHECK(cudaMemset(d_hbm, 0, hbm_sz));
        size_t n4 = hbm_sz / sizeof(float4);

        double bw = measure_hbm_baseline(d_hbm, n4, hbm_sz, blocks, threads, stream_compute);
        hbm_baselines[hi] = bw;
        printf("  HBM %6zu MiB  isolated BW = %8.1f GB/s\n", hbm_sz / MiB, bw);

        CUDA_CHECK(cudaFree(d_hbm));
    }

    double nvlink_bidi_baselines[count];
    printf("\n=== Measuring isolated NVLink baselines (bidirectional) ===\n");
    for (size_t ni = 0; ni < count; ni++) {
        size_t nvl_sz = sizes[ni];
        // Allocate buffers on both GPUs (used as both src and dst)
        CUDA_CHECK(cudaSetDevice(gpu_a));
        void* d_a;
        CUDA_CHECK(cudaMalloc(&d_a, nvl_sz));
        CUDA_CHECK(cudaMemset(d_a, 0xAB, nvl_sz));
        CUDA_CHECK(cudaSetDevice(gpu_b));
        void* d_b;
        CUDA_CHECK(cudaMalloc(&d_b, nvl_sz));
        CUDA_CHECK(cudaMemset(d_b, 0xCD, nvl_sz));

        double bw = measure_nvlink_bidi_baseline(d_a, gpu_a, d_b, gpu_b,
                                                  nvl_sz, stream_copy_ab, stream_copy_ba);
        nvlink_bidi_baselines[ni] = bw;
        printf("  NVLink %6zu MiB  bidi isolated BW = %8.1f GB/s\n",
               nvl_sz / MiB, bw);

        CUDA_CHECK(cudaSetDevice(gpu_a));
        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaSetDevice(gpu_b));
        CUDA_CHECK(cudaFree(d_b));
    }

    printf("\n=== Bidirectional contention (HBM + NVLink A<->B) ===\n");
    printf("%-12s %-12s  %-10s %-10s  %-8s %-8s  %-10s\n",
           "HBM_MiB", "NVL_MiB", "HBM_BW", "NVL_BW", "HBM_deg", "NVL_deg", "Total_BW");

    for (size_t hi = 0; hi < count; hi++) {
        size_t hbm_sz = sizes[hi];
        size_t n4 = hbm_sz / sizeof(float4);

        for (size_t ni = 0; ni < count; ni++) {
            size_t nvl_sz = sizes[ni];

            // Allocate: HBM buffer on GPU A, NVLink buffers on both GPUs
            CUDA_CHECK(cudaSetDevice(gpu_a));
            float4* d_hbm;
            void* d_nvl_a;
            CUDA_CHECK(cudaMalloc(&d_hbm, hbm_sz));
            CUDA_CHECK(cudaMemset(d_hbm, 0, hbm_sz));
            CUDA_CHECK(cudaMalloc(&d_nvl_a, nvl_sz));
            CUDA_CHECK(cudaMemset(d_nvl_a, 0xAB, nvl_sz));
            CUDA_CHECK(cudaSetDevice(gpu_b));
            void* d_nvl_b;
            CUDA_CHECK(cudaMalloc(&d_nvl_b, nvl_sz));
            CUDA_CHECK(cudaMemset(d_nvl_b, 0xCD, nvl_sz));

            CUDA_CHECK(cudaSetDevice(gpu_a));

            // Warmup: HBM kernel + bidi NVLink
            for (int i = 0; i < WARMUP_ITERS; i++) {
                kernel_hbm_stress<<<blocks, threads, 0, stream_compute>>>(d_hbm, n4, 1);
                CUDA_CHECK(cudaMemcpyPeerAsync(d_nvl_b, gpu_b, d_nvl_a, gpu_a,
                                                nvl_sz, stream_copy_ab));
                CUDA_CHECK(cudaMemcpyPeerAsync(d_nvl_a, gpu_a, d_nvl_b, gpu_b,
                                                nvl_sz, stream_copy_ba));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream_compute));
            CUDA_CHECK(cudaStreamSynchronize(stream_copy_ab));
            CUDA_CHECK(cudaStreamSynchronize(stream_copy_ba));

            // Timed — per-device events
            // HBM events on GPU A (stream_compute is on GPU A)
            CUDA_CHECK(cudaSetDevice(gpu_a));
            cudaEvent_t hbm_start, hbm_stop;
            CUDA_CHECK(cudaEventCreate(&hbm_start));
            CUDA_CHECK(cudaEventCreate(&hbm_stop));
            // NVLink A→B events on GPU A (stream_copy_ab is on GPU A)
            cudaEvent_t nvl_ab_start, nvl_ab_stop;
            CUDA_CHECK(cudaEventCreate(&nvl_ab_start));
            CUDA_CHECK(cudaEventCreate(&nvl_ab_stop));
            // NVLink B→A events on GPU B (stream_copy_ba is on GPU B)
            CUDA_CHECK(cudaSetDevice(gpu_b));
            cudaEvent_t nvl_ba_start, nvl_ba_stop;
            CUDA_CHECK(cudaEventCreate(&nvl_ba_start));
            CUDA_CHECK(cudaEventCreate(&nvl_ba_stop));

            // Record starts
            CUDA_CHECK(cudaSetDevice(gpu_a));
            CUDA_CHECK(cudaEventRecord(hbm_start, stream_compute));
            CUDA_CHECK(cudaEventRecord(nvl_ab_start, stream_copy_ab));
            CUDA_CHECK(cudaSetDevice(gpu_b));
            CUDA_CHECK(cudaEventRecord(nvl_ba_start, stream_copy_ba));

            // Switch back to GPU A for kernel launches
            CUDA_CHECK(cudaSetDevice(gpu_a));

            // Launch all three workloads
            for (int i = 0; i < TIMED_ITERS; i++) {
                kernel_hbm_stress<<<blocks, threads, 0, stream_compute>>>(d_hbm, n4, 1);
                CUDA_CHECK(cudaMemcpyPeerAsync(d_nvl_b, gpu_b, d_nvl_a, gpu_a,
                                                nvl_sz, stream_copy_ab));
                CUDA_CHECK(cudaMemcpyPeerAsync(d_nvl_a, gpu_a, d_nvl_b, gpu_b,
                                                nvl_sz, stream_copy_ba));
            }

            // Record stops
            CUDA_CHECK(cudaSetDevice(gpu_a));
            CUDA_CHECK(cudaEventRecord(hbm_stop, stream_compute));
            CUDA_CHECK(cudaEventRecord(nvl_ab_stop, stream_copy_ab));
            CUDA_CHECK(cudaSetDevice(gpu_b));
            CUDA_CHECK(cudaEventRecord(nvl_ba_stop, stream_copy_ba));

            CUDA_CHECK(cudaEventSynchronize(hbm_stop));
            CUDA_CHECK(cudaEventSynchronize(nvl_ab_stop));
            CUDA_CHECK(cudaEventSynchronize(nvl_ba_stop));

            float hbm_ms, nvl_ab_ms, nvl_ba_ms;
            CUDA_CHECK(cudaSetDevice(gpu_a));
            CUDA_CHECK(cudaEventElapsedTime(&hbm_ms, hbm_start, hbm_stop));
            CUDA_CHECK(cudaEventElapsedTime(&nvl_ab_ms, nvl_ab_start, nvl_ab_stop));
            CUDA_CHECK(cudaSetDevice(gpu_b));
            CUDA_CHECK(cudaEventElapsedTime(&nvl_ba_ms, nvl_ba_start, nvl_ba_stop));

            // NVLink bidi BW: total bytes = 2 * nvl_sz, wall time = max of both directions
            float nvl_wall_ms = (nvl_ab_ms > nvl_ba_ms) ? nvl_ab_ms : nvl_ba_ms;
            double hbm_bw = compute_bandwidth_GBs(2 * hbm_sz, hbm_ms / TIMED_ITERS);
            double nvl_bw = compute_bandwidth_GBs(2 * nvl_sz, nvl_wall_ms / TIMED_ITERS);
            double hbm_deg = 100.0 * (1.0 - hbm_bw / hbm_baselines[hi]);
            double nvl_deg = 100.0 * (1.0 - nvl_bw / nvlink_bidi_baselines[ni]);
            double total_bw = hbm_bw + nvl_bw;

            printf("%-12zu %-12zu  %8.1f   %8.1f    %6.1f%%  %6.1f%%   %8.1f\n",
                   hbm_sz / MiB, nvl_sz / MiB,
                   hbm_bw, nvl_bw, hbm_deg, nvl_deg, total_bw);

            fprintf(csv, "%zu,%zu,bidirectional,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
                    hbm_sz, nvl_sz,
                    hbm_baselines[hi], nvlink_bidi_baselines[ni],
                    hbm_bw, nvl_bw, hbm_deg, nvl_deg, total_bw);

            // Cleanup events
            CUDA_CHECK(cudaSetDevice(gpu_a));
            CUDA_CHECK(cudaEventDestroy(hbm_start));
            CUDA_CHECK(cudaEventDestroy(hbm_stop));
            CUDA_CHECK(cudaEventDestroy(nvl_ab_start));
            CUDA_CHECK(cudaEventDestroy(nvl_ab_stop));
            CUDA_CHECK(cudaSetDevice(gpu_b));
            CUDA_CHECK(cudaEventDestroy(nvl_ba_start));
            CUDA_CHECK(cudaEventDestroy(nvl_ba_stop));

            // Free buffers
            CUDA_CHECK(cudaSetDevice(gpu_a));
            CUDA_CHECK(cudaFree(d_hbm));
            CUDA_CHECK(cudaFree(d_nvl_a));
            CUDA_CHECK(cudaSetDevice(gpu_b));
            CUDA_CHECK(cudaFree(d_nvl_b));
        }
    }

    // Cleanup streams
    CUDA_CHECK(cudaSetDevice(gpu_a));
    CUDA_CHECK(cudaStreamDestroy(stream_compute));
    CUDA_CHECK(cudaStreamDestroy(stream_copy_ab));
    CUDA_CHECK(cudaSetDevice(gpu_b));
    CUDA_CHECK(cudaStreamDestroy(stream_copy_ba));

    const bool write_error = ferror(csv);
    if (fclose(csv) != 0 || write_error) {
        fprintf(stderr, "Failed to write results/exp3_contention.csv\n");
        return 1;
    }
    printf("\nResults written to results/exp3_contention.csv\n");
    return 0;
}
