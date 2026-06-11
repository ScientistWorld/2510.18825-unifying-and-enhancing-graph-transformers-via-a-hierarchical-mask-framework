#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: about 1 GB. Most of this is the official
# upstream repository artifacts; the Cora raw files are under 1 MB.
# Estimated disk usage after extraction: about 1 GB.
#
# You do not need to run this script during reproduction — it exists
# for future portability. Write it to download to workspace-local
# paths (data/, checkpoints/) instead of the shared directories
# so a future user with just the workspace can run this script and get everything they need.

set -euo pipefail

cd /home/user

download_planetoid() {
  local name="$1"
  local cap="$2"
  for dataset_dir in "$cap" "$name"; do
    local raw_dir="data/downloads/datasets/Planetoid/${dataset_dir}/raw"
    mkdir -p "$raw_dir"
    for suffix in x tx allx y ty ally graph test.index; do
      local out="${raw_dir}/ind.${name}.${suffix}"
      local url="https://raw.githubusercontent.com/kimiyoung/planetoid/master/data/ind.${name}.${suffix}"
      [ -s "$out" ] || curl -L --fail "$url" -o "$out"
    done
  done
}

download_planetoid cora Cora
download_planetoid citeseer CiteSeer

# Optional official artifacts: cached METIS masks, random splits, and released
# checkpoints. This is intentionally idempotent and uses the verified upstream
# repository cited by the paper.
if [ ! -e data/downloads/M3Dphormer-upstream ]; then
  git clone https://github.com/null-xyj/M3Dphormer.git data/downloads/M3Dphormer-upstream
fi

# The compute nodes have no internet, and the official code expects the
# released random splits and METIS-augmented masks under method/M3Dphormer.
mkdir -p method/M3Dphormer/splits method/M3Dphormer/AugEdges method/M3Dphormer/AugEdges_b
cp --update=none data/downloads/M3Dphormer-upstream/splits/cora-split.npy method/M3Dphormer/splits/cora-split.npy
cp --update=none data/downloads/M3Dphormer-upstream/AugEdges/cora_128_1.pt method/M3Dphormer/AugEdges/cora_128_1.pt
cp --update=none data/downloads/M3Dphormer-upstream/AugEdges_b/cora_128_1.pt method/M3Dphormer/AugEdges_b/cora_128_1.pt
cp --update=none data/downloads/M3Dphormer-upstream/splits/citeseer-split.npy method/M3Dphormer/splits/citeseer-split.npy
cp --update=none data/downloads/M3Dphormer-upstream/AugEdges/citeseer_192_1.pt method/M3Dphormer/AugEdges/citeseer_192_1.pt
cp --update=none data/downloads/M3Dphormer-upstream/AugEdges_b/citeseer_192_1.pt method/M3Dphormer/AugEdges_b/citeseer_192_1.pt

mkdir -p data/splits
cp --update=none data/downloads/M3Dphormer-upstream/splits/cora-split.npy data/splits/cora-split.npy
cp --update=none data/downloads/M3Dphormer-upstream/splits/citeseer-split.npy data/splits/citeseer-split.npy
