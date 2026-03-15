#!/usr/bin/env bash
set -euo pipefail

# 一键脚本：用于初学者快速完成 构建/运行/nsys/ncu 采集。
# 用法：
#   ./tools/one_click.sh build
#   ./tools/one_click.sh run
#   ./tools/one_click.sh nsys
#   ./tools/one_click.sh ncu
#   ./tools/one_click.sh gui
#   ./tools/one_click.sh export
#   ./tools/one_click.sh all

MODE="${1:-all}"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-build}"
NCU_SET="${NCU_SET:-full}"
GUI_REPORT="${GUI_REPORT:-$ROOT_DIR/report_memory_multi.nsys-rep}"
EXPORT_DIR="${EXPORT_DIR:-$ROOT_DIR/exports}"

build_project() {
  echo "[build] cmake configure + build"
  cmake -S "$ROOT_DIR" -B "$ROOT_DIR/$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$ROOT_DIR/$BUILD_DIR" -j
}

run_all_bins() {
  echo "[run] memory_single"
  "$ROOT_DIR/$BUILD_DIR/memory_single"

  echo "[run] memory_multi"
  "$ROOT_DIR/$BUILD_DIR/memory_multi"

  echo "[run] compute_single"
  "$ROOT_DIR/$BUILD_DIR/compute_single"

  echo "[run] compute_multi"
  "$ROOT_DIR/$BUILD_DIR/compute_multi"
}

profile_nsys() {
  if ! command -v nsys >/dev/null 2>&1; then
    echo "[nsys] nsys not found"
    echo "[hint] 请先安装 Nsight Systems，或把 nsys 加入 PATH"
    return 1
  fi

  echo "[nsys] report_memory_single"
  nsys profile --force-overwrite=true --trace=cuda,osrt --sample=none \
    -o "$ROOT_DIR/report_memory_single" "$ROOT_DIR/$BUILD_DIR/memory_single"

  echo "[nsys] report_memory_multi"
  nsys profile --force-overwrite=true --trace=cuda,osrt --sample=none \
    -o "$ROOT_DIR/report_memory_multi" "$ROOT_DIR/$BUILD_DIR/memory_multi"

  echo "[nsys] report_compute_single"
  nsys profile --force-overwrite=true --trace=cuda,osrt --sample=none \
    -o "$ROOT_DIR/report_compute_single" "$ROOT_DIR/$BUILD_DIR/compute_single"

  echo "[nsys] report_compute_multi"
  nsys profile --force-overwrite=true --trace=cuda,osrt --sample=none \
    -o "$ROOT_DIR/report_compute_multi" "$ROOT_DIR/$BUILD_DIR/compute_multi"
}

profile_ncu() {
  if ! command -v ncu >/dev/null 2>&1; then
    echo "[ncu] ncu not found"
    echo "[hint] 请先安装 Nsight Compute，或把 ncu 加入 PATH"
    return 1
  fi

  echo "[ncu] ncu_memory_single"
  ncu --set "$NCU_SET" --target-processes all --force-overwrite \
    -o "$ROOT_DIR/ncu_memory_single" "$ROOT_DIR/$BUILD_DIR/memory_single"

  echo "[ncu] ncu_compute_single"
  ncu --set "$NCU_SET" --target-processes all --force-overwrite \
    -o "$ROOT_DIR/ncu_compute_single" "$ROOT_DIR/$BUILD_DIR/compute_single"
}

open_gui() {
  if ! command -v nsys-ui >/dev/null 2>&1; then
    echo "[gui] nsys-ui not found"
    echo "[hint] 请在桌面环境安装 Nsight Systems GUI（nsys-ui）"
    return 1
  fi

  if [[ -z "${DISPLAY:-}" ]]; then
    echo "[gui] DISPLAY is empty, 当前会话无图形显示"
    echo "[hint] 在本机桌面终端运行，或使用 SSH X11 转发（ssh -X / -Y）"
    return 1
  fi

  if [[ ! -f "$GUI_REPORT" ]]; then
    echo "[gui] report not found: $GUI_REPORT"
    echo "[hint] 先执行: ./tools/one_click.sh nsys"
    return 1
  fi

  echo "[gui] open $GUI_REPORT"
  nsys-ui "$GUI_REPORT"
}

export_reports() {
  if ! command -v nsys >/dev/null 2>&1; then
    echo "[export] nsys not found"
    echo "[hint] 导出 nsys 报告需要 nsys 命令"
    return 1
  fi

  mkdir -p "$EXPORT_DIR"

  local reports=()
  while IFS= read -r rep; do
    reports+=("$rep")
  done < <(find "$ROOT_DIR" -maxdepth 1 -type f -name 'report_*.nsys-rep' | sort)

  if [[ ${#reports[@]} -eq 0 ]]; then
    echo "[export] no nsys reports found"
    echo "[hint] 先执行: ./tools/one_click.sh nsys"
    return 1
  fi

  for rep in "${reports[@]}"; do
    local base
    base="$(basename "$rep" .nsys-rep)"

    echo "[export] cuda api+gpu summary csv for $base"
    nsys stats --force-export=true --report cuda_api_gpu_sum --format csv \
      --output "$EXPORT_DIR/${base}_cuda_api_gpu_sum" "$rep"

    echo "[export] kernel summary csv for $base"
    nsys stats --force-export=true --report cuda_gpu_kern_sum --format csv \
      --output "$EXPORT_DIR/${base}_cuda_gpu_kern_sum" "$rep"

    echo "[export] memory time summary csv for $base"
    nsys stats --force-export=true --report cuda_gpu_mem_time_sum --format csv \
      --output "$EXPORT_DIR/${base}_cuda_gpu_mem_time_sum" "$rep"
  done

  echo "[export] done -> $EXPORT_DIR"
}

case "$MODE" in
  build)
    build_project
    ;;
  run)
    run_all_bins
    ;;
  nsys)
    profile_nsys
    ;;
  ncu)
    profile_ncu
    ;;
  gui)
    open_gui
    ;;
  export)
    export_reports
    ;;
  all)
    build_project
    run_all_bins
    profile_nsys
    profile_ncu
    ;;
  *)
    echo "unknown mode: $MODE"
    echo "usage: $0 [build|run|nsys|ncu|gui|export|all]"
    exit 1
    ;;
esac

echo "[done] mode=$MODE"
