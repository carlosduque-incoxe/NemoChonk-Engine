#!/usr/bin/env bash
# Synthetic inventories only. No SSH, Docker, or host interface probes.
set -euo pipefail
source "$(dirname "$0")/../scripts/tp4_cluster.sh"

log() { :; }
die() { echo "$*" >&2; exit 1; }
worker_ids() { seq 1 $((TP - 1)); }
whost() { echo "$1"; }
ip() {
  if [[ "$*" == *"addr show"* ]]; then
    echo "1: mgmt inet 192.0.2.1/24"
    echo "2: rdma inet 198.18.1.1/24"
  else
    echo "dev rdma src 198.18.1.1"
  fi
}
node_inventory() {
  local r="${1:-0}" subnets=(1 2 3 4)
  echo "default mgmt"
  echo "lan mgmt 192.0.2.$((1+r))/24"
  echo "ssh 192.0.2.1"
  case "${fabric}" in
    ring)
      # 0 -> 2 -> 1 -> 3 -> 0
      local first=(1 2 1 3) second=(4 3 2 4)
      subnets=("${first[r]}" "${second[r]}")
      ;;
    mesh) subnets=(1 2) ;;
    broken) subnets=("$((1+r))") ;;
  esac
  for s in "${subnets[@]}"; do echo "dev${s} hca${s} 198.18.${s}.$((1+r))/24 3"; done
}
node_route() { echo "master ok"; echo "bootdev control 10000"; }
wfn_n() {
  if [[ "$2" == node_inventory ]]; then
    node_inventory "$1"
  else
    node_route
    echo "client 192.0.2.$((1+$1))"
  fi
}

unset NC_RDMA_MESH NFS_SERVER NFS_SERVER1 NFS_SERVER2 NFS_SERVER3
MASTER_PORT=12345 NCCL_PORT=12346 NCCL_CHANNELS=4
check_fabric() (
  local fabric="$1" TP="$2" NC_RDMA_TOPO="${3:-auto}" WORKER_WEIGHTS="${4:-nfs}"
  local MASTER_ADDR_DEFAULT=1 MASTER_ADDR=198.18.1.1
  tp4_detect_links
  tp4_rank_env 1
  [[ "${NC_RDMA_TOPO}" == "${fabric}" ]]
  if [[ "${fabric}" == ring ]]; then
    [[ "${MASTER_ADDR}" == 192.0.2.1 && "${RANK_ENV[*]}" == *NC_TP_MASTER=192.0.2.1* ]]
    [[ "${RANK_ENV[*]}" == *NC_RDMA_TOPO=ring* && "${RANK_ENV[*]}" != *NCCL* ]]
    if [[ "${WORKER_WEIGHTS}" == nfs ]]; then
      [[ "$(tp4_nfs_server 1)" == 192.0.2.1 && "${LINK_WORKER_ADDR[1]}" == 192.0.2.2 ]]
    fi
  else
    [[ "${MASTER_ADDR}" == 198.18.1.1 && "${RANK_ENV[*]}" == *NCCL_IB_HCA=hca1,hca2* ]]
    [[ "${RANK_ENV[*]}" == *NCCL_IB_GID_INDEX=3* ]]
  fi
)
check_fabric ring 4
check_fabric ring 4 ring check
check_fabric mesh 4
check_fabric mesh 2
if check_fabric broken 4 2>/dev/null || check_fabric ring 4 mesh 2>/dev/null; then exit 1; fi
echo "TP launcher topology OK"
