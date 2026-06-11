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
# Estimated total download size: about 15 MB. The Planetoid raw files are
# small; the largest files are the official M3Dphormer augmentation caches.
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
download_planetoid pubmed PubMed

upstream_commit="0a3acaa5f4927d21d17ee8ab46ecfc4b209e0606"
upstream_base="https://raw.githubusercontent.com/null-xyj/M3Dphormer/${upstream_commit}"

download_upstream_file() {
  local rel="$1"
  local out="data/downloads/M3Dphormer-official/${rel}"
  mkdir -p "$(dirname "$out")"
  [ -s "$out" ] || curl -L --fail "${upstream_base}/${rel}" -o "$out"
}

install_upstream_file() {
  local rel="$1"
  local out="$2"
  local cached="data/downloads/M3Dphormer-official/${rel}"
  download_upstream_file "$rel"
  mkdir -p "$(dirname "$out")"
  [ -s "$out" ] || cp "$cached" "$out"
}

# The compute nodes have no internet, and the official code expects the
# released random splits and METIS-augmented masks under method/M3Dphormer.
mkdir -p method/M3Dphormer/splits method/M3Dphormer/AugEdges method/M3Dphormer/AugEdges_b
install_upstream_file splits/cora-split.npy method/M3Dphormer/splits/cora-split.npy
install_upstream_file AugEdges/cora_128_1.pt method/M3Dphormer/AugEdges/cora_128_1.pt
install_upstream_file AugEdges_b/cora_128_1.pt method/M3Dphormer/AugEdges_b/cora_128_1.pt
install_upstream_file splits/citeseer-split.npy method/M3Dphormer/splits/citeseer-split.npy
install_upstream_file AugEdges/citeseer_192_1.pt method/M3Dphormer/AugEdges/citeseer_192_1.pt
install_upstream_file AugEdges_b/citeseer_192_1.pt method/M3Dphormer/AugEdges_b/citeseer_192_1.pt
install_upstream_file splits/pubmed-split.npy method/M3Dphormer/splits/pubmed-split.npy
install_upstream_file AugEdges/pubmed_224_1.pt method/M3Dphormer/AugEdges/pubmed_224_1.pt
install_upstream_file AugEdges_b/pubmed_224_1.pt method/M3Dphormer/AugEdges_b/pubmed_224_1.pt

mkdir -p data/splits
install_upstream_file splits/cora-split.npy data/splits/cora-split.npy
install_upstream_file splits/citeseer-split.npy data/splits/citeseer-split.npy
install_upstream_file splits/pubmed-split.npy data/splits/pubmed-split.npy
