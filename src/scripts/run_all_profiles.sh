#!/usr/bin/env bash
set -euo pipefail

# Comprehensive nsys profiling suite: Run all configurations and collect profiles automatically
# This script runs benchmarks with nsys profiling enabled and downloads all .nsys-rep files

NAMESPACE="bench"
RESULTS_DIR="./results"
PROFILES_DIR="./results/profiles"
IMAGE="fra.ocir.io/frntrd2vyxvi/models:mistraltraining-nsys-v1"
TIMEOUT=1200  # 20 minutes per job (profiling takes longer)
STEPS=50      # Fewer steps for profiling

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

echo "=================================================================="
echo -e "${CYAN}  Distributed Training Profiling Suite (nsys)${NC}"
echo "=================================================================="
echo "Namespace:    $NAMESPACE"
echo "Results dir:  $RESULTS_DIR"
echo "Profiles dir: $PROFILES_DIR"
echo "Image:        $IMAGE"
echo "Timeout:      ${TIMEOUT}s per job"
echo "Steps:        $STEPS (reduced for profiling)"
echo ""

# Create results directories
mkdir -p "$RESULTS_DIR"
mkdir -p "$PROFILES_DIR"

# Profiling configurations
# Format: "STRATEGY WORLD_SIZE SEQ_LEN TIER"
BENCHMARKS=(
  # DDP profiling
  "ddp 2 2048 A"

  # FSDP profiling
  "fsdp 2 2048 A"

  # DeepSpeed ZeRO-2 profiling
  "zero2 2 2048 A"

  # DeepSpeed ZeRO-3 profiling
  "zero3 2 2048 A"
)

TOTAL=${#BENCHMARKS[@]}
COMPLETED=0
FAILED=0

echo "Total profiles to collect: $TOTAL"
echo ""

# Function to collect profiles from a job
collect_profiles() {
    local job_name=$1
    local strategy=$2
    local world_size=$3

    echo "Collecting profiles from $job_name..."

    # Get master pod name
    local master_pod
    master_pod=$(kubectl -n "$NAMESPACE" get pods -l job-name="$job_name" -o jsonpath='{.items[0].metadata.name}' 2>/dev/null) || true

    if [ -z "$master_pod" ]; then
        echo -e "${YELLOW}  Warning: No pod found for $job_name${NC}"
        return 1
    fi

    echo "  Pod: $master_pod"

    # Create profile directory for this benchmark
    local profile_subdir="${PROFILES_DIR}/${strategy}-ws${world_size}"
    mkdir -p "$profile_subdir"

    # List profiles in pod
    echo "  Checking for profiles in pod..."
    local profile_list
    profile_list=$(kubectl -n "$NAMESPACE" exec "$master_pod" -- sh -c 'ls -1 /results/profiles/*.nsys-rep 2>/dev/null || echo ""') || true

    if [ -n "$profile_list" ]; then
        local profile_count
        profile_count=$(echo "$profile_list" | grep -c "nsys-rep" || echo "0")
        echo "  Found $profile_count profile(s)"

        # Copy each profile individually
        echo "$profile_list" | while IFS= read -r profile_path; do
            if [ -n "$profile_path" ]; then
                local filename
                filename=$(basename "$profile_path")
                echo "  Copying: $filename"
                kubectl cp "$NAMESPACE/$master_pod:$profile_path" "$profile_subdir/$filename" 2>/dev/null || {
                    echo "    Failed to copy $filename"
                }
            fi
        done

        # Verify local files
        local local_files
        local_files=$(ls -1 "$profile_subdir"/*.nsys-rep 2>/dev/null | wc -l | tr -d ' ') || local_files="0"

        if [ "$local_files" -gt "0" ]; then
            echo -e "${GREEN}  Downloaded $local_files profile(s) to: $profile_subdir/${NC}"
            ls -lh "$profile_subdir"/*.nsys-rep 2>/dev/null || true
            return 0
        fi
    fi

    echo -e "${YELLOW}  No profiles found or download failed${NC}"

    # Debug: show what's in the results directory
    echo "  Debug: Contents of /results in pod:"
    kubectl -n "$NAMESPACE" exec "$master_pod" -- ls -la /results/ 2>/dev/null || echo "    Could not list /results"
    kubectl -n "$NAMESPACE" exec "$master_pod" -- ls -la /results/profiles/ 2>/dev/null || echo "    Could not list /results/profiles"

    return 1
}

# Function to run a single profiling benchmark
run_profile() {
    local strategy=$1
    local world_size=$2
    local seq_len=$3
    local tier=$4

    local job_name="bench-master-${strategy}-ws${world_size}-seq${seq_len}"
    local worker_job_name="bench-workers-${strategy}-ws${world_size}-seq${seq_len}"

    echo "=================================================================="
    echo -e "${BLUE}[$((COMPLETED + 1))/$TOTAL]${NC} Profiling: ${strategy} | WS=${world_size} | Seq=${seq_len} | Tier=${tier}"
    echo "=================================================================="

    # Clean up any existing jobs with same name
    kubectl -n "$NAMESPACE" delete job "$job_name" --ignore-not-found=true 2>/dev/null || true
    kubectl -n "$NAMESPACE" delete job "$worker_job_name" --ignore-not-found=true 2>/dev/null || true
    sleep 2

    # Launch the profiling job with ENABLE_PROFILING=1
    echo "Launching profiling job..."
    ENABLE_PROFILING=1 ./scripts/launch_multi.sh \
        --strategy "$strategy" \
        --world-size "$world_size" \
        --seq-len "$seq_len" \
        --tier "$tier" \
        --steps "$STEPS" \
        --image "$IMAGE"

    echo "Waiting for profiling job to complete (timeout: ${TIMEOUT}s)..."

    # Wait for master job to complete
    if kubectl -n "$NAMESPACE" wait \
        --for=condition=complete \
        --timeout="${TIMEOUT}s" \
        "job/$job_name" 2>/dev/null; then

        echo -e "${GREEN}  Master job completed successfully${NC}"

        # Give time for file writing to complete
        sleep 5

        # Collect profiles
        if collect_profiles "$job_name" "$strategy" "$world_size"; then
            COMPLETED=$((COMPLETED + 1))
            echo -e "${GREEN}  Profile collection successful${NC}"
        else
            echo -e "${YELLOW}  Profile collection failed${NC}"
            FAILED=$((FAILED + 1))
        fi
    else
        # Check if job failed
        if kubectl -n "$NAMESPACE" wait \
            --for=condition=failed \
            --timeout=10s \
            "job/$job_name" 2>/dev/null; then

            echo -e "${RED}  Job failed!${NC}"
            kubectl -n "$NAMESPACE" logs "job/$job_name" --tail=50 || true
        else
            echo -e "${RED}  Job timed out after ${TIMEOUT}s${NC}"
        fi
        FAILED=$((FAILED + 1))
    fi

    # Cleanup jobs
    echo "Cleaning up jobs..."
    kubectl -n "$NAMESPACE" delete job "$job_name" --ignore-not-found=true 2>/dev/null || true
    kubectl -n "$NAMESPACE" delete job "$worker_job_name" --ignore-not-found=true 2>/dev/null || true

    echo ""
    sleep 5  # Brief pause between benchmarks
}

# Main execution loop
START_TIME=$(date +%s)

for benchmark in "${BENCHMARKS[@]}"; do
    read -r strategy world_size seq_len tier <<< "$benchmark"
    run_profile "$strategy" "$world_size" "$seq_len" "$tier"
done

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

# Summary
echo "=================================================================="
echo -e "${CYAN}  Profiling Suite Summary${NC}"
echo "=================================================================="
echo "Total profiles:   $TOTAL"
echo -e "${GREEN}Completed:${NC}        $COMPLETED"
echo -e "${RED}Failed:${NC}           $FAILED"
echo "Duration:         $((DURATION / 60))m $((DURATION % 60))s"
echo ""

# List all collected profiles
echo "=================================================================="
echo "  Collected Profiles"
echo "=================================================================="
if [ -d "$PROFILES_DIR" ]; then
    find "$PROFILES_DIR" -name "*.nsys-rep" -exec ls -lh {} \; 2>/dev/null || echo "No profiles found"
    echo ""

    TOTAL_SIZE=$(find "$PROFILES_DIR" -name "*.nsys-rep" -exec du -ch {} + 2>/dev/null | tail -1 | cut -f1 || echo "0")
    echo "Total profile size: $TOTAL_SIZE"
fi

echo ""
echo "=================================================================="
echo -e "${GREEN}  Profiling Suite Complete!${NC}"
echo "=================================================================="
echo ""
echo "Profile files are in: $PROFILES_DIR/"
echo ""
echo "Next steps:"
echo "  1. Copy profiles to local machine:"
echo "     scp -r opc@\$(hostname):~/full-training/results/profiles/ ./local-profiles/"
echo ""
echo "  2. View profiles in nsys-ui (on machine with GUI):"
echo "     nsys-ui ./local-profiles/<strategy>-ws<N>/*.nsys-rep"
echo ""
echo "  3. Generate stats report:"
echo "     nsys stats ./local-profiles/<strategy>-ws<N>/*.nsys-rep"
echo ""

exit 0
