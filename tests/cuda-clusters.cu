/* SPDX-License-Identifier: MIT */

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace cg = cooperative_groups;

constexpr int blocks = 4;
constexpr int threads = 64;

__global__ void exchange_cluster_shared(int *result) {
    __shared__ int values[threads];
    __shared__ int received[threads];
    const auto cluster = cg::this_cluster();
    const unsigned rank = cluster.block_rank();
    const unsigned peer = rank ^ (cluster.num_blocks() - 1);
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;

    values[threadIdx.x] = index + 1;
    cluster.sync();
    const int *remote = cluster.map_shared_rank(values, peer);
    const int readback = remote[threadIdx.x];
    int *destination = cluster.map_shared_rank(received, peer);
    destination[threadIdx.x] = (index + 1) * 3;
    cluster.sync();
    result[2 * index] = readback;
    result[2 * index + 1] = received[threadIdx.x];
}

static void check(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

int main(int argc, char **argv) {
    const bool mig = argc == 2 && std::strcmp(argv[1], "--mig") == 0;
    if (argc != 1 && !mig) {
        std::fprintf(stderr, "Usage: %s [--mig]\n", argv[0]);
        return EXIT_FAILURE;
    }
    int supported = 0;
    check(cudaDeviceGetAttribute(&supported, cudaDevAttrClusterLaunch, 0), "query cluster launch");
    std::printf("CUDA cluster launch attribute: %d\n", supported);
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(blocks);
    config.blockDim = dim3(threads);
    int max_width = 2;
    if (mig) {
        max_width = 0;
        if (supported) {
            // The maximum can be smaller on a MIG instance and depends on the kernel.
            check(cudaOccupancyMaxPotentialClusterSize(&max_width, exchange_cluster_shared, &config),
                  "query MIG cluster width");
            if (max_width < 1) {
                std::fprintf(stderr, "CUDA reported invalid MIG cluster width %d\n", max_width);
                return EXIT_FAILURE;
            }
        }
        std::printf("CUDA MIG cluster maximum: %d\n", max_width);
        if (!supported) {
            return EXIT_SUCCESS;
        }
    }
    if (!supported) {
        std::fprintf(stderr, "CUDA driver reports no cluster launch support\n");
        return EXIT_FAILURE;
    }

    int *device = nullptr;
    int result[2 * blocks * threads];
    check(cudaMalloc(&device, sizeof(result)), "allocate result");
    for (const unsigned width : {1u, 2u}) {
        if (width > static_cast<unsigned>(max_width)) {
            continue;
        }
        check(cudaMemset(device, 0, sizeof(result)), "clear result");
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeClusterDimension;
        attribute.val.clusterDim = {width, 1, 1};
        config.attrs = &attribute;
        config.numAttrs = 1;
        check(cudaLaunchKernelEx(&config, exchange_cluster_shared, device), "launch cluster kernel");
        check(cudaMemcpy(result, device, sizeof(result), cudaMemcpyDeviceToHost), "read cluster result");

        for (unsigned block = 0; block < blocks; ++block) {
            for (unsigned thread = 0; thread < threads; ++thread) {
                const unsigned index = block * threads + thread;
                const int expected = (block ^ (width - 1)) * threads + thread + 1;
                if (result[2 * index] != expected || result[2 * index + 1] != 3 * expected) {
                    std::fprintf(stderr, "cluster width %u: block %u thread %u read %d, received %d,"
                                 " expected %d and %d\n", width, block, thread, result[2 * index],
                                 result[2 * index + 1], expected, 3 * expected);
                    return EXIT_FAILURE;
                }
            }
        }
        std::printf("CUDA cluster width %u passed\n", width);
    }
    check(cudaFree(device), "free result");
    return EXIT_SUCCESS;
}
