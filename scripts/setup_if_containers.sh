#!/usr/bin/env bash
# Provision 6 isolated sibling containers geniesim3_if_gpu2..geniesim3_if_gpu7 on GPUs 2..7.
# Strictly avoids chmod 777, preserves GPU 0 (SAM3), GPU 1, and container geniesim3 untouched,
# and boots sequentially waiting for GENIESIM_READY to prevent /workspace egg-info races.
set -euo pipefail

R="/mnt/disks/agibot"
BENCH="/workspace/source/geniesim_benchmark/src/geniesim_benchmark/benchmark"

sudo install -d -o 1004 -g 1005 -m 0755 "$R/if_workers"

for G in 2 3 4 5 6 7; do
  NAME="geniesim3_if_gpu${G}"
  W="$R/if_workers/gpu${G}"
  sudo install -d -o 1005 -g 1006 -m 0755 "$W" "$W/output" "$W/saved_task" "$W/omni_logs"

  if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || echo false)" = "true" ] && \
     docker logs "$NAME" 2>&1 | grep -q "GENIESIM_READY"; then
    echo "[if_containers] $NAME already running and GENIESIM_READY"
    docker exec -u isaac-sim "$NAME" bash -lc "id && test -w /workspace/output && test -w ${BENCH}/saved_task"
    continue
  fi

  docker rm -f "$NAME" >/dev/null 2>&1 || true
  docker run -d \
    --name "$NAME" \
    --network host \
    --gpus "\"device=${G}\"" \
    --shm-size=8g \
    -e HOST_UID=1005 \
    -e HOST_GID=1006 \
    -e GENIESIM_BREAK_SYSTEM_PKGS=0 \
    -e GENIESIM_CHOWN_KIT_PATH=/usr/local/lib/python3.12/dist-packages/isaacsim/kit \
    -e GENIESIM_OVRTX_CACHE_PATH=/usr/local/lib/python3.12/dist-packages/ovrtx/bin/cache \
    -e GENIESIM_ISAACSIM_KIT_CACHE_PATH=/usr/local/lib/python3.12/dist-packages/isaacsim/kit/cache \
    -e GENIESIM_PY_CMD=omni_python \
    -e ACCEPT_EULA=Y \
    -e PRIVACY_CONSENT=Y \
    -e OMNI_KIT_ACCEPT_EULA=Y \
    -v "$W/omni_logs:/home/isaac-sim/.nvidia-omniverse/logs:rw" \
    -v "$R/assets/GenieSimAssets:/geniesim_assets:rw" \
    -v "$R/cache/geniesim/config:/home/isaac-sim/.nvidia-omniverse/config:rw" \
    -v "$R/cache/geniesim/data:/home/isaac-sim/.local/share/ov/data:rw" \
    -v "$R/cache/geniesim/pkg:/home/isaac-sim/.local/share/ov/pkg:rw" \
    -v "$R/src/genie_sim:/workspace:rw" \
    -v "$R/src/genie_sim/docker/entrypoint.sh:/usr/local/bin/geniesim-entrypoint:ro" \
    -v "/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin:ro" \
    -v "$R/cache/geniesim/cache/main:/home/isaac-sim/.cache:rw" \
    -v "$R/cache/geniesim/cache/computecache:/home/isaac-sim/.nv/ComputeCache:rw" \
    -v "$W/output:/workspace/output:rw" \
    -v "$W/saved_task:${BENCH}/saved_task:rw" \
    registry.agibot.com/genie-sim/geniesim3:latest tail -f /dev/null

  echo "[if_containers] Waiting for $NAME to reach GENIESIM_READY (sequential boot avoids /workspace egg-info races)..."
  ready=0
  for _ in $(seq 1 80); do
    if docker logs "$NAME" 2>&1 | grep -q "GENIESIM_READY"; then
      ready=1
      break
    fi
    sleep 3
  done
  if [ "$ready" -ne 1 ]; then
    echo "ERROR: $NAME did not reach GENIESIM_READY within 240s" >&2
    docker logs "$NAME" | tail -n 50 >&2
    exit 1
  fi
  docker exec -u isaac-sim "$NAME" bash -lc "id && test -w /workspace/output && test -w ${BENCH}/saved_task"
  echo "[if_containers] $NAME ready on physical GPU ${G} (in-container CUDA ordinal 0)"
done
