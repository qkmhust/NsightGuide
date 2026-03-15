#include "common.hpp"

#include <iostream>
#include <vector>

// 计算密集核函数：通过大量 FMA 抬高算术强度，
// 让瓶颈从内存带宽转向 SM 计算吞吐。
__global__ void heavy_fma_kernel(const float* x, float* y, int n, int inner_iters) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    float v = x[idx];
    // 禁止编译器完全展开，保留可观察的循环结构。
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
  // inner_iters 越大，单位元素计算量越大。
  const int n = 1 << 24;
  const int iters = 100;
  const int inner_iters = 512;

  // -------------------- 2) Host 数据准备 --------------------
  // 单流 + 一次性输入拷贝，重点观察核函数计算性能。
  std::vector<float> h_x(n, 1.0f);
  std::vector<float> h_y(n, 0.0f);

  float* d_x = nullptr;
  float* d_y = nullptr;
  size_t bytes = static_cast<size_t>(n) * sizeof(float);

  // -------------------- 3) 设备内存与初始拷贝 --------------------
  CUDA_CHECK(cudaMalloc(&d_x, bytes));
  CUDA_CHECK(cudaMalloc(&d_y, bytes));
  CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice));

  // 常见 launch 配置。
  const int block = 256;
  const int grid = (n + block - 1) / block;

  // -------------------- 4) Event 计时对象 --------------------
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  // -------------------- 5) 核函数循环 --------------------
  // 计时窗口仅覆盖 kernel 循环。
  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iters; ++i) {
    heavy_fma_kernel<<<grid, block>>>(d_x, d_y, n, inner_iters);
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  CUDA_CHECK(cudaGetLastError());

  float total_ms = elapsed_ms(start, stop);
  float avg_ms = total_ms / static_cast<float>(iters);

  // -------------------- 6) 指标估算 --------------------
  // 每轮 inner loop 有 2 次 FMA。
  // 1 次 FMA = 2 FLOP（乘 + 加），所以每轮约 4 FLOP。
  double flops_per_elem = static_cast<double>(inner_iters) * 4.0;
  double gflops = (flops_per_elem * static_cast<double>(n)) / (avg_ms / 1000.0) / 1e9;

  CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, bytes, cudaMemcpyDeviceToHost));

  std::cout << "[compute_single] n=" << n << ", iters=" << iters
            << ", inner_iters=" << inner_iters << "\n";
  std::cout << "avg kernel time: " << avg_ms << " ms\n";
  std::cout << "estimated throughput: " << gflops << " GFLOP/s\n";
  std::cout << "sample y[0]: " << h_y[0] << "\n";

  // -------------------- 7) 资源释放 --------------------
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_y));
  return 0;
}
