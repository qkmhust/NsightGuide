#include "common.hpp"

#include <iostream>
#include <vector>

// ============================================================================
// 实验目标（memory_bound_multi_stream）：
// - 与单流版本保持相同算法和规模。
// - 通过多个 stream 展示拷贝/计算重叠的可能性。
// - 用端到端时间观察“并发策略是否真的收益”。
// ============================================================================

// 与单流版本相同的 SAXPY 核函数。
__global__ void saxpy_kernel(const float* x, float* y, float a, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    y[idx] = a * x[idx] + y[idx];
  }
}

int main() {
  // -------------------- 1) 参数区 --------------------
  // 仍保持与单流相同的问题规模，便于公平对比。
  const int n = 1 << 24;
  const int iters = 200;
  const float a = 2.0f;

  // 多流设置：将总数据切为多个 chunk 并发提交。
  const int num_streams = 4;
  const int chunk = n / num_streams;
  const size_t bytes = static_cast<size_t>(n) * sizeof(float);
  const size_t chunk_bytes = static_cast<size_t>(chunk) * sizeof(float);

  // -------------------- 2) Host 数据准备（pinned） --------------------
  float* h_x = nullptr;
  float* h_y = nullptr;
  // 多流重叠拷贝通常建议使用 pinned 内存。
  CUDA_CHECK(cudaMallocHost(&h_x, bytes));
  CUDA_CHECK(cudaMallocHost(&h_y, bytes));
  for (int i = 0; i < n; ++i) {
    h_x[i] = 1.0f;
    h_y[i] = 2.0f;
  }

  float* d_x = nullptr;
  float* d_y = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, bytes));
  CUDA_CHECK(cudaMalloc(&d_y, bytes));

  // -------------------- 3) Stream 创建 --------------------
  // 创建多个 stream：每个流独立处理一段数据。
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
  // 端到端计时：包含 H2D、kernel、D2H。
  CUDA_CHECK(cudaEventRecord(start));
  for (int iter = 0; iter < iters; ++iter) {
    for (int s = 0; s < num_streams; ++s) {
      int offset = s * chunk;

      // 同一 stream 内顺序执行；不同 stream 之间可并发。
      CUDA_CHECK(cudaMemcpyAsync(d_x + offset, h_x + offset, chunk_bytes,
                                 cudaMemcpyHostToDevice, streams[s]));
      CUDA_CHECK(cudaMemcpyAsync(d_y + offset, h_y + offset, chunk_bytes,
                                 cudaMemcpyHostToDevice, streams[s]));

      saxpy_kernel<<<grid, block, 0, streams[s]>>>(d_x + offset, d_y + offset, a,
                                                   chunk);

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
  // 端到端字节量近似：
  // H2D(x,y) + kernel 读写(x,y,y) + D2H(y)。
  double bytes_per_iter = static_cast<double>(n) * sizeof(float) * 6.0;
  double gbps = (bytes_per_iter / (avg_ms / 1000.0)) / 1e9;

  std::cout << "[memory_multi] n=" << n << ", iters=" << iters
            << ", streams=" << num_streams << "\n";
  std::cout << "avg loop time: " << avg_ms << " ms\n";
  std::cout << "estimated end-to-end bandwidth: " << gbps << " GB/s\n";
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
