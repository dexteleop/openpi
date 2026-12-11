#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
python_bin=python3
build_dir="$src/build"
args=(-DBUILD_TESTING=ON -DENABLE_ASAN=OFF -DCMAKE_BUILD_TYPE=Release)
while (($#)); do
    case "$1" in
        --python) python_bin=$2; shift 2 ;;
        --horus-demo-dir) args+=("-DHORUS_DEMO_DIR=$(realpath "$2")"); shift 2 ;;
        --asan) build_dir="$src/build-asan"; args+=(-DENABLE_ASAN=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo); shift ;;
        --build-tests) args+=(-DBUILD_TESTING=ON); shift ;;
        *) echo "Unknown build option: $1" >&2; exit 2 ;;
    esac
done
python_path=$(realpath -s "$(command -v "$python_bin")")
cmake -S "$src" -B "$build_dir" -G Ninja "-DPython3_EXECUTABLE=$python_path" "${args[@]}"
cmake --build "$build_dir" --parallel 3
ctest --test-dir "$build_dir" --output-on-failure
