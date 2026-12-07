#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

checkout_author() {
    local destination=$1 url=$2 revision=$3
    if [[ ! -e "$destination/.git" ]]; then
        mkdir -p "$destination"
        git -C "$destination" init -q
        git -C "$destination" remote add origin "$url"
    fi
    if ! git -C "$destination" rev-parse --verify HEAD >/dev/null 2>&1; then
        git -C "$destination" fetch --depth=1 "$url" "$revision"
        git -C "$destination" checkout --detach FETCH_HEAD
    fi
    if [[ $(git -C "$destination" rev-parse HEAD) != "$revision" ]]; then
        printf 'Expected %s at %s. Move your existing checkout aside before running setup.\n' "$destination" "$revision" >&2
        return 1
    fi
}

clbf=third_party/CLBF
xgboost=$clbf/thirdparty/xgboost
benchmark=benchmark_results/seven-10b-80-20-9419
state=${BLOOM_NATIVE_DIR:-.local-clbf}
build=$state/build

checkout_author "$clbf" https://github.com/atsukisato/CascadedLBF.git 5927949a3df1789a6dead4adc6e33a844f1b94c9
checkout_author third_party/FastPLBF https://github.com/atsukisato/FastPLBF.git 9491e7e990adee43753856aca135db4045e6eb7a
git -C "$clbf" submodule update --init --depth 1 -- thirdparty/xgboost
git -C "$xgboost" submodule update --init --depth 1 -- dmlc-core

cmake -S "$xgboost" -B "$build/xgboost" -DCMAKE_BUILD_TYPE=Release \
    -DKEEP_BUILD_ARTIFACTS_IN_BINARY_DIR=ON -DUSE_CUDA=OFF
cmake --build "$build/xgboost" --target xgboost --parallel "${BUILD_JOBS:-2}"

mkdir -p "$build/bin" "$state/bin"
cp -L "$build/xgboost/lib/libxgboost.so" "$build/bin/"
flags=(-std=c++17 -O3 -DNDEBUG -march=native -fno-strict-aliasing -I/usr/include/eigen3
       -I"$clbf/src" -I"$clbf/experiment/utils" -I"$clbf/thirdparty" -I"$xgboost/include"
       -I"$clbf/thirdparty/fastfilter_cpp/src" -I"$clbf/thirdparty/fastfilter_cpp/src/bloom")
compile() {
    local name=$1
    shift
    g++ "${flags[@]}" "$@" -L"$build/bin" '-Wl,-rpath,$ORIGIN' -lxgboost -o "$build/bin/$name"
}

for name in train_xgboost construct_bloom test_bloom construct_clbf test_clbf test_sandwichedlbf; do
    case "$name" in
        *_xgboost) source_dir=xgboost ;;
        *_bloom) source_dir=bloom ;;
        *_clbf) source_dir=clbf ;;
        *_sandwichedlbf) source_dir=sandwichedlbf ;;
    esac
    compile "$name" "$clbf/experiment/$source_dir/$name.cpp"
done
compile construct_sandwich_fixed "$benchmark/construct_sandwich_fixed.cpp"
compile bloom_single_80_20 -DMETHOD=1 "$benchmark/native_single.cpp"
compile sandwichedlbf_single_80_20 -DMETHOD=2 "$benchmark/native_single.cpp"
compile clbf_single_80_20 -DMETHOD=3 "$benchmark/native_single.cpp"
install -m 755 "$build/bin/"* "$state/bin/"
printf 'Native programs ready in %s/bin\n' "$state"
