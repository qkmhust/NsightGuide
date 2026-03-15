cmake_minimum_required(VERSION 3.20)
project(NsightGuide LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Build simple binaries that are easy to profile in Nsight.
add_executable(memory_single src/memory_bound_single_stream.cu)
add_executable(memory_multi src/memory_bound_multi_stream.cu)
add_executable(compute_single src/compute_bound_single_stream.cu)
add_executable(compute_multi src/compute_bound_multi_stream.cu)

foreach(t memory_single memory_multi compute_single compute_multi)
  target_compile_options(${t} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endforeach()
