#pragma once

#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>

// ============================================================================
// 这个头文件只做两件事：
// 1) 统一 CUDA API 错误检查。
// 2) 提供简单的 Event 计时函数。
// 这样四个示例文件都能保持主流程清晰。
// ============================================================================

// 统一的 CUDA 错误检查宏：任何 CUDA API 调用失败时立即退出，
// 便于初学者快速定位问题。
#define CUDA_CHECK(call)                                                           \
  do {                                                                             \
    cudaError_t err__ = (call);                                                    \
    if (err__ != cudaSuccess) {                                                    \
      std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " -> "     \
                << cudaGetErrorString(err__) << std::endl;                         \
      std::exit(EXIT_FAILURE);                                                     \
    }                                                                              \
  } while (0)

// 读取两个 CUDA Event 之间的毫秒时间。
// 这里返回 GPU 视角时间，常用于核函数或一段异步操作的计时。
inline float elapsed_ms(cudaEvent_t start, cudaEvent_t stop) {
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  return ms;
}
