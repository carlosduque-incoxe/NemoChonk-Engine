#!/usr/bin/env bash
# Flash FITQ 2.0 TP=4. The shared launcher discovers switched and switchless
# fabrics. On a ring, TCP control and optional NFS use the management LAN.
# Defaults: FP8 KV+Idx cache, 1M context, 5.96M pooled KV tokens (23296 pages), 16 concurrent slots.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd -P)"
export FITQ="${FITQ:-1}"
export TP="${TP:-4}"
export MEM_NEED_GIB="${MEM_NEED_GIB:-92}"
export MAX_SEQ_LEN="${MAX_SEQ_LEN:-1048576}"
export MAX_SLOTS="${MAX_SLOTS:-16}"
export HTTP_WORKERS="${HTTP_WORKERS:-2}"
export MAX_BATCH="${MAX_BATCH:-10240}"
export NC_KV_POOL_PAGES="${NC_KV_POOL_PAGES:-23296}"
export NC_SPARK_MEM_RESERVE_GIB="${NC_SPARK_MEM_RESERVE_GIB:-7}"
export NC_FITQ2_TP2_VISION_RANK1="${NC_FITQ2_TP2_VISION_RANK1:-1}"
exec "${ROOT}/start-flash-tp4.sh" "$@"
