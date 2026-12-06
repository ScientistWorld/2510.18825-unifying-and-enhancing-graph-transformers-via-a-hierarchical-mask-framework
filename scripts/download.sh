#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container or
# submitting compute jobs. Idempotent: every fetch is skipped if the file exists.
#
# Estimated total download size: about 15 MB (Planetoid Cora/CiteSeer raw files,
# the filtered Squirrel graph, and the official M3Dphormer split / METIS caches).
# Optional: FETCH_OFFICIAL_CHECKPOINTS=1 also fetches the authors' released
# M3Dphormer weights (about 330 MB) used only by the hardening diagnostics.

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

# Filtered Squirrel (Platonov et al., ICLR 2023), the version the paper uses.
mkdir -p data/downloads/datasets/Hetero
[ -s data/downloads/datasets/Hetero/squirrel_filtered.npz ] || curl -L --fail \
  "https://github.com/yandex-research/heterophilous-graphs/raw/main/data/squirrel_filtered.npz" \
  -o data/downloads/datasets/Hetero/squirrel_filtered.npz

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
mkdir -p method/M3Dphormer/splits method/M3Dphormer/AugEdges method/M3Dphormer/AugEdges_b data/splits
for spec in cora:128 citeseer:192 squirrel:96; do
  ds="${spec%%:*}"; p="${spec##*:}"
  install_upstream_file "splits/${ds}-split.npy" "method/M3Dphormer/splits/${ds}-split.npy"
  install_upstream_file "AugEdges/${ds}_${p}_1.pt" "method/M3Dphormer/AugEdges/${ds}_${p}_1.pt"
  install_upstream_file "AugEdges_b/${ds}_${p}_1.pt" "method/M3Dphormer/AugEdges_b/${ds}_${p}_1.pt"
  # data/splits/*.npy are also committed; this restores them if missing.
  install_upstream_file "splits/${ds}-split.npy" "data/splits/${ds}-split.npy"
done

if [ "${FETCH_OFFICIAL_CHECKPOINTS:-0}" = "1" ]; then
  for ds in cora citeseer squirrel; do
    for k in 0 1 2 3 4; do
      install_upstream_file "models/${ds}/M3Dphormer_${k}.pt" "method/M3Dphormer/models/${ds}/M3Dphormer_${k}.pt"
    done
  done
fi
