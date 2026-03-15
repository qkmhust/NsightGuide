#include "common.hpp"

#include <iostream>

// ============================================================================
// 实验目标（compute_bound_multi_stream）：
// - 在计算密集 workload 上尝试多流并发。
// - 观察“核函数并发 + 传输开销”对端到端结果的综合影响。
// - 对比 compute_single，理解并发并不总是等于更快。
// ============================================================================

// 与单流版本同样的计算密集核函数。
__global__ void heavy_fma_kernel(const float* x, float* y, int n, int inner_iters) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    float v = x[idx];
    // 保留循环结构，便于 Nsight 观察指令和 stall 特征。
    #pragma unroll 1
    for (int i = 0; i < inner_iters; ++i) {
      v = fmaf(v, 1.000001f, 0.000001f);
      v = fmaf(v, 0.999999f, 0.000002f);
    }
    y[idx] = v;
  }
}

int main() {
  // -------------------- 1) 参数区 --------------------
  // 与单流保持相同规模，重点对比流并发策略带来的变化。
  const int n = 1 << 24;
  const int iters = 100;
  const int inner_iters = 512;

  // 将数据均分到多个 stream。
  const int num_streams = 4;
  const int chunk = n / num_streams;
  const size_t bytes = static_cast<size_t>(n) * sizeof(float);
  const size_t chunk_bytes = static_cast<size_t>(chunk) * sizeof(float);

  // -------------------- 2) Host 数据准备（pinned） --------------------
  float* h_x = nullptr;
  float* h_y = nullptr;
  // 多流异步拷贝使用 pinned host 内存效果更稳定。
  CUDA_CHECK(cudaMallocHost(&h_x, bytes));
  CUDA_CHECK(cudaMallocHost(&h_y, bytes));
  for (int i = 0; i < n; ++i) {
    h_x[i] = 1.0f;
    h_y[i] = 0.0f;
  }

  float* d_x = nullptr;
  float* d_y = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, bytes));
  CUDA_CHECK(cudaMalloc(&d_y, bytes));

  // -------------------- 3) Stream 创建 --------------------
  // 创建多个 stream，后续每个 stream 处理一个 chunk。
  cudaStream_t streams[num_streams];
  for (int s = 0; s < num_streams; ++s) {
    CUDA_CHECK(cudaStreamCreate(&streams[s]));
  }

  const int block = 256;
  const int grid = (chunk + block - 1) / block;

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  // -------------------- 4) 端到端计时窗口 --------------------
  // 端到端计时：包含 H2D + kernel + D2H。
  CUDA_CHECK(cudaEventRecord(start));
  for (int iter = 0; iter < iters; ++iter) {
    for (int s = 0; s < num_streams; ++s) {
      int offset = s * chunk;

      // 同一 stream 内仍按顺序执行；不同 stream 可重叠。
      CUDA_CHECK(cudaMemcpyAsync(d_x + offset, h_x + offset, chunk_bytes,
                                 cudaMemcpyHostToDevice, streams[s]));
      heavy_fma_kernel<<<grid, block, 0, streams[s]>>>(d_x + offset, d_y + offset,
                                                       chunk, inner_iters);
      CUDA_CHECK(cudaMemcpyAsync(h_y + offset, d_y + offset, chunk_bytes,
                                 cudaMemcpyDeviceToHost, streams[s]));
    }
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  CUDA_CHECK(cudaGetLastError());

  float total_ms = elapsed_ms(start, stop);
  float avg_ms = total_ms / static_cast<float>(iters);

  // -------------------- 5) 指标估算 --------------------
  // 该值是“端到端吞吐”估算，受拷贝与并发效率共同影响。
  double flops_per_elem = static_cast<double>(inner_iters) * 4.0;
  double gflops = (flops_per_elem * static_cast<double>(n)) / (avg_ms / 1000.0) / 1e9;

  std::cout << "[compute_multi] n=" << n << ", iters=" << iters
            << ", inner_iters=" << inner_iters << ", streams=" << num_streams
            << "\n";
  std::cout << "avg loop time: " << avg_ms << " ms\n";
  std::cout << "estimated end-to-end throughput: " << gflops << " GFLOP/s\n";
  std::cout << "sample y[0]: " << h_y[0] << "\n";

  // -------------------- 6) 资源释放 --------------------
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  for (int s = 0; s < num_streams; ++s) {
    CUDA_CHECK(cudaStreamDestroy(streams[s]));
  }
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_y));
  CUDA_CHECK(cudaFreeHost(h_x));
  CUDA_CHECK(cudaFreeHost(h_y));
  return 0;
}
