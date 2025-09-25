#!/usr/bin/env bash
set -euo pipefail

echo "======================================================="
echo "  OCI OKE Distributed Training with nsys Profiling"
echo "======================================================="
date

export STRATEGY="${STRATEGY:-ddp}"             # ddp | fsdp | zero2 | zero3
export WORLD_SIZE="${WORLD_SIZE:-1}"

# Compute RANK from JOB_COMPLETION_INDEX (for Kubernetes Indexed Jobs)
if [ -n "${JOB_COMPLETION_INDEX:-}" ]; then
  export RANK=$((JOB_COMPLETION_INDEX + 1))
  echo "Computed RANK=$RANK from JOB_COMPLETION_INDEX=$JOB_COMPLETION_INDEX"
else
  export RANK="${RANK:-0}"
fi

export LOCAL_RANK="${LOCAL_RANK:-0}"

# For master (rank 0), use POD_IP if available, otherwise use MASTER_ADDR env var
if [ "$RANK" = "0" ] && [ -n "${POD_IP:-}" ]; then
  export MASTER_ADDR="$POD_IP"
  echo "Master using POD_IP: $MASTER_ADDR"
else
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
fi

export MASTER_PORT="${MASTER_PORT:-29500}"
export SEQ_LEN="${SEQ_LEN:-2048}"
export TIER="${TIER:-A}"                       # A | B
export STEPS="${STEPS:-50}"
export WARMUP_STEPS="${WARMUP_STEPS:-5}"
export PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-1}"
export GRAD_ACCUM="${GRAD_ACCUM:-1}"
export SYNTHETIC="${SYNTHETIC:-true}"
export RESULTS_DIR="${RESULTS_DIR:-/results}"

# Profiling configuration
export ENABLE_PROFILING="${ENABLE_PROFILING:-0}"
export NSYS_OUTPUT_DIR="${NSYS_OUTPUT_DIR:-/results/profiles}"
export NSYS_TRACE_OPTIONS="${NSYS_TRACE_OPTIONS:-cuda,nvtx,osrt,cudnn,cublas}"

echo ""
echo "=== Configuration ==="
echo "  STRATEGY=$STRATEGY"
echo "  WORLD_SIZE=$WORLD_SIZE"
echo "  RANK=$RANK"
echo "  LOCAL_RANK=$LOCAL_RANK"
echo "  MASTER_ADDR=$MASTER_ADDR"
echo "  MASTER_PORT=$MASTER_PORT"
echo "  SEQ_LEN=$SEQ_LEN"
echo "  TIER=$TIER"
echo "  STEPS=$STEPS"
echo "  PER_DEVICE_BATCH=$PER_DEVICE_BATCH"
echo "  GRAD_ACCUM=$GRAD_ACCUM"
echo "  PROFILING_ENABLED=$ENABLE_PROFILING"
echo ""

# GPU check
echo "=== GPU Status ==="
nvidia-smi -L || echo "WARNING: nvidia-smi failed"
echo ""

# NCCL configuration
echo "=== NCCL Configuration ==="
echo "  NCCL_DEBUG=${NCCL_DEBUG:-INFO}"
echo "  NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}"
echo "  NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-auto}"
echo ""

# Check nsys availability
if command -v nsys &> /dev/null; then
    NSYS_VERSION=$(nsys --version | head -1)
    echo "=== nsys Available ==="
    echo "  $NSYS_VERSION"
    echo ""
else
    echo "=== WARNING: nsys not found ==="
    if [ "$ENABLE_PROFILING" = "1" ]; then
        echo "  ERROR: Profiling enabled but nsys not installed!"
        exit 1
    fi
fi

# Build training command arguments
ARGS="--strategy ${STRATEGY} --world-size ${WORLD_SIZE} --rank ${RANK} --local-rank ${LOCAL_RANK} --master-addr ${MASTER_ADDR} --master-port ${MASTER_PORT} --seq-len ${SEQ_LEN} --tier ${TIER} --steps ${STEPS} --warmup-steps ${WARMUP_STEPS} --per-device-batch ${PER_DEVICE_BATCH} --grad-accum ${GRAD_ACCUM} --results-dir ${RESULTS_DIR}"

if [[ "${SYNTHETIC}" == "true" ]]; then
    ARGS="${ARGS} --synthetic"
fi

if [[ "${STRATEGY}" == "zero2" ]]; then
    ARGS="${ARGS} --deepspeed-config /app/configs/deepspeed/zero2.json"
fi

if [[ "${STRATEGY}" == "zero3" ]]; then
    ARGS="${ARGS} --deepspeed-config /app/configs/deepspeed/zero3.json"
fi

if [[ "${STRATEGY}" == "fsdp" ]]; then
    ARGS="${ARGS} --fsdp-config /app/configs/fsdp/fsdp_config.yaml"
fi

TRAIN_CMD="python -u /app/benchmarking/train_harness.py ${ARGS}"

# Launch with or without profiling
if [ "$ENABLE_PROFILING" = "1" ]; then
    echo "======================================================="
    echo "  PROFILING MODE ENABLED (nsys)"
    echo "======================================================="

    # Create profile output directory
    mkdir -p ${NSYS_OUTPUT_DIR}

    # Generate profile filename
    PROFILE_NAME="${STRATEGY}_ws${WORLD_SIZE}_rank${RANK}_$(date +%Y%m%d_%H%M%S)"
    PROFILE_PATH="${NSYS_OUTPUT_DIR}/${PROFILE_NAME}"

    echo "Profile Configuration:"
    echo "  Output: ${PROFILE_PATH}.nsys-rep"
    echo "  Trace: ${NSYS_TRACE_OPTIONS}"
    echo ""

    echo "=== Launching Training with nsys Profiling ==="
    echo "Command: nsys profile [options] ${TRAIN_CMD}"
    echo ""

    # Run with nsys profiling
    # NOTE: --gpu-metrics-devices removed due to privilege requirements on OKE
    # NOTE: --cpuctxsw must be process-tree, system-wide, or none (not true/false)
    nsys profile \
        --output="${PROFILE_PATH}" \
        --trace="${NSYS_TRACE_OPTIONS}" \
        --cuda-memory-usage=true \
        --sample=cpu \
        --cpuctxsw=process-tree \
        --force-overwrite=true \
        ${TRAIN_CMD}

    # Show profile results
    echo ""
    echo "======================================================="
    echo "  PROFILING COMPLETE"
    echo "======================================================="
    echo "Profile files:"
    ls -lh ${NSYS_OUTPUT_DIR}/*.nsys-rep 2>/dev/null || echo "  No .nsys-rep files found"
    echo ""
    echo "Keeping pod alive for 300 seconds to allow file copy..."
    echo "Run: kubectl cp bench/<pod>:/results/profiles/ ./profiles/"
    echo ""

    # Keep pod alive for 5 minutes to allow copying files
    sleep 300

    echo "Sleep complete. Pod will now terminate."
else
    echo "======================================================="
    echo "  NORMAL TRAINING MODE (no profiling)"
    echo "======================================================="
    echo "Command: ${TRAIN_CMD}"
    echo ""

    # Run normally without profiling
    exec ${TRAIN_CMD}
fi
