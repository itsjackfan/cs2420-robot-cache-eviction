#!/bin/bash
set -euo pipefail
ROOT=${1:?isolated setup root required}
cd "$ROOT/code"
export PYTHONPATH="$PWD:$ROOT/teacher/src:$ROOT/teacher/packages/openpi-client/src"
export OPENPI_DATA_HOME="$ROOT/openpi"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
if command -v nvcc >/dev/null 2>&1; then
  CUDA_ROOT=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
  export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_cuda_data_dir=$CUDA_ROOT"
fi
mkdir -p "$ROOT/smoke-output"
if ! ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json >/dev/null 2>&1; then
  printf '%s\n' '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}' > "$ROOT/smoke-output/nvidia_icd.json"
  export VK_ICD_FILENAMES="$ROOT/smoke-output/nvidia_icd.json"
fi
UV="$ROOT/bin/uv"
SERVER_ENV=${MME_SERVER_ENV:-$ROOT/server-env}
CLIENT_ENV=${MME_CLIENT_ENV:-$ROOT/client-env}
export JAX_COMPILATION_CACHE_DIR=${JAX_COMPILATION_CACHE_DIR:-$(dirname "$SERVER_ENV")/jax-cache}
PORT=${PORT:-18977}
"$UV" run --no-project --python "$SERVER_ENV/bin/python" python \
  scripts/tmp_train-gan/teacher/serve_window.py --repo "$ROOT/teacher" \
  --checkpoint "$ROOT/ckpts/perceptual-framesamp-modul/79999" --port "$PORT" \
  > "$ROOT/smoke-output/server.log" 2>&1 &
SERVER=$!
CLIENT=
trap 'kill "$SERVER" ${CLIENT:+"$CLIENT"} 2>/dev/null || true' EXIT
STARTED=$SECONDS
until curl --fail --silent --max-time 2 "http://127.0.0.1:$PORT/healthz" >/dev/null; do
  kill -0 "$SERVER" || { tail -60 "$ROOT/smoke-output/server.log"; exit 1; }
  (( SECONDS - STARTED < 900 )) || { echo "Server startup timed out"; exit 1; }
  sleep 2
done
ARGS=()
if [[ "${INFERENCE_ONLY:-0}" == 1 ]]; then ARGS+=(--inference-only); fi
"$UV" run --no-project --python "$CLIENT_ENV/bin/python" python \
  scripts/tmp_train-gan/teacher/smoke_window.py --port "$PORT" "${ARGS[@]}" \
  > "$ROOT/smoke-output/client.log" 2>&1 &
CLIENT=$!
while kill -0 "$CLIENT" 2>/dev/null; do
  kill -0 "$SERVER" || { tail -60 "$ROOT/smoke-output/server.log"; exit 1; }
  sleep 2
done
wait "$CLIENT" || { tail -60 "$ROOT/smoke-output/client.log"; exit 1; }
cat "$ROOT/smoke-output/client.log"
