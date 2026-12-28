// Four processes, one GPU per process, no weights. See README for the env.
#include "nc_tp.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

using namespace nc;

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(status));
        std::abort();
    }
}

template<class T>
static T* allocate(size_t n) {
    T* p = nullptr;
    check(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

int main() {
    const char* master = std::getenv("NC_TP_MASTER");
    const char* r = std::getenv("NC_TP_RANK");
    const char* port = std::getenv("NC_TP_MASTER_PORT");
    const char* world = std::getenv("NC_TP_WORLD");
    if (!master || !r || (world && std::atoi(world) != 4)) {
        std::fprintf(stderr, "Set NC_TP_MASTER and NC_TP_RANK on each of four nodes.\n");
        return 2;
    }
    const int rank = std::atoi(r);
    setenv("NC_RDMA_TOPO", "ring", 0);
    check(cudaSetDevice(0));
    TpCommunicator tp;
    if (!tp.init(4, rank, master, port ? std::atoi(port) : 29591) || !tp.rdma_active()) return 1;
    const auto& ch = tp.rdma_dev();
    cudaStream_t st;
    check(cudaStreamCreate(&st));
    int failed = 0;
    auto bench = [&](const char* name, size_t bytes, auto launch) {
        const int iters = bytes > 262144 ? 8 : 64;
        for (int i = 0; i < 4; ++i) launch();
        check(cudaStreamSynchronize(st));
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) launch();
        check(cudaStreamSynchronize(st));
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        if (!rank) std::printf("%-15s %9zu B  %8.2f us  %6.2f GB/s\n", name, bytes, us, bytes / (1000 * us));
    };
    auto verify = [&](const char* name, auto* ptr, size_t n, auto expected) {
        using T = std::remove_pointer_t<decltype(ptr)>;
        std::vector<T> got(n);
        check(cudaMemcpy(got.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i) {
            if (float(got[i]) != expected(i)) {
                std::fprintf(stderr, "rank %d %s mismatch at %zu/%zu: %g expected %g\n",
                             rank, name, i, n, double(float(got[i])), double(expected(i)));
                failed = 1;
                break;
            }
        }
    };

    // Cross both the rail threshold and the old NCCL fallback limits.
    for (int bytes : {8, 28, 256, 11264, 32764, 32768, 32772, 45056, 262148, 1048576, 2097152, 9437184}) {
        const int n = bytes / 4;
        auto pattern = [=](int p, size_t i) { return float(1000 * p + (i + n) % 509); };
        std::vector<float> input(n);
        for (int i = 0; i < n; ++i) input[i] = pattern(rank, i);
        float* in = allocate<float>(n);
        float* out = allocate<float>(4 * n);
        check(cudaMemcpy(in, input.data(), bytes, cudaMemcpyHostToDevice));
        bench("allreduce", bytes, [&] { launch_rdma_allreduce_f32(ch, in, out, n, st); });
        auto sum = [&](size_t i) { return 6000 + 4 * pattern(0, i); };
        verify("allreduce", out, n, sum);

        const int rows = bytes > int(ch.cap) ? 9 : 1;
        const int cols = n / rows;
        bench("gather+ack", bytes, [&] {
            launch_rdma_gather_rows_f32_to_root(ch, in, rank ? nullptr : out, rows, cols, st);
        });
        if (!rank) verify("gather", out, 4 * n, [&](size_t i) {
            return pattern((i / cols) % 4, (i / (4 * cols)) * cols + i % cols);
        });

        auto gathered = [&](size_t i) { return pattern(i / n, i % n); };
        bench("allgather", bytes, [&] { tp.allgather_f32(in, out, n, st); });
        verify("allgather", out, 4 * n, gathered);
        check(cudaMemsetAsync(out, 0, bytes * 4, st));
        tp.allgather_i32(reinterpret_cast<int32_t*>(in), reinterpret_cast<int32_t*>(out), n, st);
        check(cudaStreamSynchronize(st));
        verify("allgather_i32", out, 4 * n, gathered);

        check(cudaMemcpyAsync(out, in, bytes, cudaMemcpyDeviceToDevice, st));
        bench("broadcast+ack", bytes, [&] { tp.broadcast_i32(reinterpret_cast<int32_t*>(out), n, st); });
        verify("broadcast", out, n, [&](size_t i) { return pattern(0, i); });
        check(cudaMemcpyAsync(out, in, bytes, cudaMemcpyDeviceToDevice, st));
        tp.broadcast_bf16(out, n * 2, st);
        tp.allreduce_f32_inplace(in, n, st);
        check(cudaStreamSynchronize(st));
        verify("broadcast_bf16", out, n, [&](size_t i) { return pattern(0, i); });
        verify("inplace", in, n, sum);
        check(cudaFree(in));
        check(cudaFree(out));
    }

    // Distinct per-destination shards. The last case wraps both SIGNAL_TX
    // banks repeatedly with multiple 512-row chunks in flight.
    for (int bytes : {16, 256, 11264, 32752, 32768, 32784, 262160, 1048576, 2097152, 8388608}) {
        const int width = bytes > int(ch.cap) ? 2048 : bytes / 2;
        const int owned = bytes / (2 * width);
        const int n = 4 * owned * width;
        auto value = [](size_t i) { return float(i % 23); };
        std::vector<__nv_bfloat16> input(n);
        for (int i = 0; i < n; ++i) input[i] = __float2bfloat16(rank + value(i));
        auto* in = allocate<__nv_bfloat16>(n);
        auto* out = allocate<__nv_bfloat16>(n);
        check(cudaMemcpy(in, input.data(), n * 2, cudaMemcpyHostToDevice));
        bench("RS", bytes, [&] { launch_rdma_reducescatter_bf16_rows(ch, in, out, 4 * owned, width, st); });
        verify("RS", out, n / 4, [&](size_t i) {
            size_t block = std::min(owned, 128) * width;
            return 6 + 4 * value((4 * (i / block) + rank) * block + i % block);
        });
        tp.allreduce_bf16_inplace(in, n, st);
        check(cudaStreamSynchronize(st));
        verify("bf16/RS+AG", in, n, [&](size_t i) { return 6 + 4 * value(i); });
        check(cudaFree(in));
        check(cudaFree(out));
    }

    // FORCE_1RAIL with sender-dependent lengths on both sides of 32 KiB.
    constexpr int k = 8192;
    const int counts[] = {0, 7, 4095, k};
    std::vector<RdmaSparsePair> pairs(k);
    for (int i = 0; i < k; ++i) pairs[i] = {rank * k + i, float(i)};
    auto* data = allocate<RdmaSparsePair>(k);
    auto* meta = allocate<int32_t>(3);
    auto* ids = allocate<int32_t>(4 * k);
    auto* logits = allocate<double>(4 * k);
    check(cudaMemcpy(data, pairs.data(), k * sizeof(*data), cudaMemcpyHostToDevice));
    check(cudaMemcpy(meta, counts + rank, sizeof(int), cudaMemcpyHostToDevice));
    check(cudaMemset(meta + 1, 0, sizeof(int)));
    auto* summary = allocate<RdmaVerifySummary>(1);
    auto* tiles = allocate<double>(12);
    auto* best = allocate<int32_t>(4);
    auto* target = allocate<float>(4 * k);
    auto* scalar = allocate<float>(2);
    RdmaVerifySummary local{double(rank), 0, 0, rank, 1};
    check(cudaMemcpy(summary, &local, sizeof(local), cudaMemcpyHostToDevice));
    check(cudaMemcpy(scalar, &local.single_lgt, sizeof(float), cudaMemcpyHostToDevice));

    // Three posts per replay rotate the slot assignments. The in-place sum
    // changes every time, so stale payloads cannot pass by repeating a pattern.
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    launch_rdma_dist_draft_allgather(ch, data, meta, meta + 1, 1, k, 4 * k, ids, logits, meta + 2, st);
    launch_rdma_dist_verify_gather(ch, summary, data, meta, meta + 1, 1, 4, 4096,
                                   tiles, tiles + 4, tiles + 8, best, scalar + 1, target, st);
    tp.allreduce_f32_inplace(scalar, 1, st);
    check(cudaStreamEndCapture(st, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    for (int i = 0; i < 12; ++i) check(cudaGraphLaunch(exec, st));
    check(cudaStreamSynchronize(st));
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    verify("graph sum", scalar, 1, [](size_t) { return float(1 << 24); });
    if (!rank) verify("verify ids", best, 4, [](size_t i) { return float(i); });
    int off = 0;
    for (int p = 1; p < 4; ++p) {
        verify("sparse ids", ids + off, counts[p], [=](size_t i) { return float(p * k + i); });
        verify("sparse logits", logits + off, counts[p], [](size_t i) { return float(i); });
        if (!rank) verify("verify targets", target + p * k, counts[p], [](size_t i) { return float(i); });
        off += counts[p];
    }
    verify("sparse count", meta + 2, 1, [=](size_t) { return float(off); });
    check(cudaFree(summary));
    check(cudaFree(tiles));
    check(cudaFree(best));
    check(cudaFree(target));
    check(cudaFree(scalar));
    check(cudaFree(data));
    check(cudaFree(meta));
    check(cudaFree(ids));
    check(cudaFree(logits));
    check(cudaStreamDestroy(st));

    if (rank == 0) {
        for (int p = 1; p < 4; ++p) {
            int bad = 0;
            if (!tp.recv_from_worker(p, &bad, sizeof(bad)) || bad) failed = 1;
        }
        std::printf("Ring collectives %s\n", failed ? "FAILED" : "passed");
    } else if (!tp.send_to_master(&failed, sizeof(failed))) return 1;
    return failed;
}
