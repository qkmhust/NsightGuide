# NsightGuide

一个面向初学者的最小 CUDA C++ 教学仓库，用来学习：

1. memory-bound 与 compute-bound 的差异
2. 单流与多流的差异
3. 如何用 Nsight Systems / Nsight Compute 做性能分析

## 1. 项目结构

- src/memory_bound_single_stream.cu
- src/memory_bound_multi_stream.cu
- src/compute_bound_single_stream.cu
- src/compute_bound_multi_stream.cu
- src/common.hpp
- tools/one_click.sh

## 2. 快速开始

### 2.1 环境要求

1. NVIDIA Driver
2. CUDA Toolkit（含 nvcc）
3. CMake >= 3.20
4. 一张可用的 NVIDIA GPU

### 2.2 编译

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### 2.3 运行

```bash
./build/memory_single
./build/memory_multi
./build/compute_single
./build/compute_multi
```

## 3. 一键脚本

先赋权限：

```bash
chmod +x tools/one_click.sh
```

常用命令：

```bash
./tools/one_click.sh build
./tools/one_click.sh run
./tools/one_click.sh nsys
./tools/one_click.sh ncu
./tools/one_click.sh export
./tools/one_click.sh gui
./tools/one_click.sh all
```

可选环境变量：

1. BUILD_DIR（默认 build）
2. NCU_SET（默认 full）
3. GUI_REPORT（默认 report_memory_multi.nsys-rep）
4. EXPORT_DIR（默认 exports）

## 4. Nsight Systems 使用说明

### 4.1 采集

```bash
nsys profile -o report_memory_single ./build/memory_single
nsys profile -o report_memory_multi ./build/memory_multi
nsys profile -o report_compute_single ./build/compute_single
nsys profile -o report_compute_multi ./build/compute_multi
```

### 4.2 常用参数

1. -o <name>：输出文件前缀
2. --trace=cuda,osrt：采集 CUDA 与 OS Runtime
3. --sample=none：关闭 CPU 采样，降低干扰
4. --force-overwrite=true：覆盖旧报告

### 4.3 打开 GUI

```bash
nsys-ui report_memory_multi.nsys-rep
```

如果报错 `could not connect to display`，说明当前是无图形会话，需要在桌面环境中运行，或者使用 SSH X11 转发。

## 5. Nsight Compute 使用说明

基础命令：

```bash
ncu --set full --target-processes all -o ncu_memory_single ./build/memory_single
ncu --set full --target-processes all -o ncu_compute_single ./build/compute_single
```

常用参数：

1. --set full：完整指标集合
2. --target-processes all：覆盖子进程
3. --kernel-name <regex>：只采集指定 kernel
4. --launch-skip N / --launch-count M：跳过 warmup 后采样

## 6. 如何读结果

建议先看这几类信息：

1. Timeline 是否出现 H2D/KERNEL/D2H 重叠
2. DRAM 利用率（memory-bound 通常更高）
3. SM 利用率（compute-bound 通常更高）
4. Warp Stall 原因分布

## 7. 代码阅读建议

四个 `.cu` 文件都已按执行流程写了中文注释，建议按顺序阅读：

1. memory_bound_single_stream.cu（最简单基线）
2. memory_bound_multi_stream.cu（加入 stream 并发）
3. compute_bound_single_stream.cu（提高算术强度）
4. compute_bound_multi_stream.cu（计算密集 + 并发）

## 8. 推送到 GitHub

如果远程仓库已配置好：

```bash
git add .
git commit -m "feat: add beginner CUDA Nsight guide with commented kernels"
git push origin main
```

如果 `origin` 没配置或推送失败：

1. 配置远程地址（HTTPS 或 SSH）
2. 确认有仓库写权限
3. 确认本机已登录凭据（PAT/SSH key）
