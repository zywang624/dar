#!/usr/bin/env bash
# Pretrain one experiment with GPT-NeoX v1.0 + the DAR patches, inside the
# Docker image built from the patched gpt-neox/ (see README.md).
#
# usage: bash train.sh <size> <experiment> [extra.yml ...]
#   size        70M | 160M | 410M
#   experiment  a config name in configs/<size>/, e.g. dar_d128_w128
#   extra.yml   optional overrides, merged last (path relative to this directory)
# env:
#   IMAGE  Docker image (default: dar-neox)
#   GPUS   value for `docker run --gpus` (default: all; the paper uses 8 A100s)
#
# Checkpoints go to checkpoints/pythia-<size>/<experiment>/ and logs to logs/.
# Re-running the same command resumes from the latest checkpoint.
set -euo pipefail

if [[ $# -lt 2 ]]; then
  sed -n '2,14p' "$0"
  exit 1
fi
size=$1
exp=$2
shift 2
extra=()
for f in "$@"; do extra+=("../$f"); done
tag=$(echo "$size" | tr 'A-Z' 'a-z')
HERE=$(dirname "$(realpath "$0")")
cd "$HERE"

for f in "configs/$size/pythia-$tag.yml" "configs/$size/$exp.yml"; do
  [[ -f "$f" ]] || { echo "missing $f" >&2; exit 1; }
done
[[ -f gpt-neox/megatron/model/dar.py ]] || { echo "gpt-neox is not patched: run bash setup_neox.sh" >&2; exit 1; }
[[ -e data/pythia_pile_idxmaps/pile_0.87_deduped_text_document.bin ]] ||
  { echo "missing data/pythia_pile_idxmaps (see README.md)" >&2; exit 1; }
mkdir -p checkpoints logs

# data/ may be a symlink to another disk: mount its target as well (NeoX writes
# its index-map cache next to the data, so the mount is writable).
data=$(realpath data)
docker run --rm --name "dar_${tag}_${exp}" --gpus "${GPUS:-all}" --shm-size 8g --ipc host \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$HERE:$HERE" -v "$data:$data" -w "$HERE/gpt-neox" "${IMAGE:-dar-neox}" \
  python deepy.py train.py "../configs/$size/pythia-$tag.yml" "../configs/$size/$exp.yml" \
  ../configs/local_setup.yml ${extra[@]+"${extra[@]}"}
