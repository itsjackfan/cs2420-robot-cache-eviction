#!/bin/bash
# Once per synced code dir <root>/<user>/<project>/code/<exp>/ on a FASRC login node: bash compute/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
P=$(cd ../.. && pwd)  # <root>/<user>/<project>
SCRATCH=/n/netscratch/ydu_lab/Lab/jfan425/cs2420-robot-cache-eviction  # = FASRC.scratch/<user>/<project>
mkdir -p "$SCRATCH/data"
[ -e "$P/data" ] || ln -s "$SCRATCH/data" "$P/data"  # LIBERO HDF5 cache (cfg.data.download_dir) on netscratch
LIBERO=$P/LIBERO  # clone shared by all experiments (cfg.data.libero_root)
LIBERO_COMMIT=8f1084e3132a39270c3a13ebe37270a43ece2a01
[ -d "$LIBERO" ] || git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO"
git -C "$LIBERO" checkout "$LIBERO_COMMIT"
uv sync --group sim
