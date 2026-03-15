#include "common.hpp"

#include <cmath>
#include <iostream>
#include <vector>

// ============================================================================
// 实验目标（memory_bound_single_stream）：
// - 给出“单流 + 低算术强度”基线。
// - 在 Nsight Systems 中观察串行执行节奏。
// - 在 Nsight Compute 中观察带宽相关特征。
// ============================================================================

// SAXPY: y = a*x + y
// 这个核函数每个元素计算量很小，读写内存占比高，适合演示 memory-bound。
__global__ void saxpy_kernel(const float* x, float* y, float a, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    y[idx] = a * x[idx] + y[idx];
  }
}

int main() {
  // -------------------- 1) 参数区 --------------------
  // n: 元素数量（总工作规模）
  // iters: 重复执行次数（拉长运行时间，便于 Nsight 采样）
  const int n = 1 << 24;
  const int iters = 200;
  const float a = 2.0f;

  // -------------------- 2) Host 数据准备 --------------------
  // 单流版本使用 pageable host 内存，结构最简单。
  std::vector<float> h_x(n, 1.0f);
  std::vector<float> h_y(n, 2.0f);

  float* d_x = nullptr;
  float* d_y = nullptr;
  size_t bytes = static_cast<size_t>(n) * sizeof(float);

  // -------------------- 3) 设备内存与初始拷贝 --------------------
  // 1) 申请设备内存
  // 2) 拷贝输入到 GPU
  CUDA_CHECK(cudaMalloc(&d_x, bytes));
  CUDA_CHECK(cudaMalloc(&d_y, bytes));
  CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_y, h_y.data(), bytes, cudaMemcpyHostToDevice));

  // 常见配置：256 线程/块。
  const int block = 256;
  const int grid = (n + block - 1) / block;

  // -------------------- 4) Event 计时对象 --------------------
  // 使用 Event 统计核函数总时间。
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  // -------------------- 5) 核函数循环 --------------------
  // 单流下，kernel launch 按顺序进入同一默认流。
  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iters; ++i) {
    saxpy_kernel<<<grid, block>>>(d_x, d_y, a, n);
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  CUDA_CHECK(cudaGetLastError());

  float total_ms = elapsed_ms(start, stop);
  float avg_ms = total_ms / static_cast<float>(iters);

  // -------------------- 6) 指标估算 --------------------
  // 每次迭代内存流量近似为：读 x + 读 y + 写 y。
  // 用这个值估算带宽，帮助判断是否接近 memory-bound。
  double bytes_per_iter = static_cast<double>(n) * sizeof(float) * 3.0;
  double gbps = (bytes_per_iter / (avg_ms / 1000.0)) / 1e9;

  // 回传结果，防止编译器/运行时在极端情况下把结果当作无用。
  CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, bytes, cudaMemcpyDeviceToHost));

  std::cout << "[memory_single] n=" << n << ", iters=" << iters << "\n";
  std::cout << "avg kernel time: " << avg_ms << " ms\n";
  std::cout << "estimated bandwidth: " << gbps << " GB/s\n";
  std::cout << "sample y[0]: " << h_y[0] << "\n";

  // -------------------- 7) 资源释放 --------------------
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_y));
  return 0;
}
