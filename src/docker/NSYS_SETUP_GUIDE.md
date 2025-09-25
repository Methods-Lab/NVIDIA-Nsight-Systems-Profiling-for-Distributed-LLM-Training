# NVIDIA Nsight Systems (nsys) Setup for Offline Training Environment
## Add Profiling to Your Distributed LLM Training Benchmark

**Environment:** OCI OKE, Offline Pods, CUDA 12.1, 4x A10 GPUs
**Goal:** Profile DDP, FSDP, ZeRO-2, ZeRO-3 training runs

---

## 📦 Step 1: Download nsys Offline (On Your Local Machine)

### Download nsys CLI Package

```bash
# On your local machine (with internet access)
cd /Users/deepsoni/Oracle\ Content\ -\ Accounts/Oracle\ Content/Projects/CoE_initial/CoE_base/000-AICoE-Knowledgebase/001-customers/2025-lab/LLM-training/full-training/docker/

# Create directory for offline packages
mkdir -p offline-packages
cd offline-packages

# Download Nsight Systems CLI (compatible with CUDA 12.1)
# Version: 2024.6.1 (latest stable as of Jan 2026)
wget https://developer.nvidia.com/downloads/assets/tools/secure/nsight-systems/2024_6/nsight-systems-cli-2024.6.1_2024.6.1.3-1_amd64.deb \
  -O nsight-systems-cli-2024.6.1.deb

# Verify download
ls -lh nsight-systems-cli-2024.6.1.deb
# Should be ~150-200 MB

# Alternative: Direct download link (if above doesn't work)
# Go to: https://developer.nvidia.com/nsight-systems
# Download: Nsight Systems 2024.6.1 -> CLI only -> Linux x86_64 DEB
```

**File Location:**
```
docker/offline-packages/nsight-systems-cli-2024.6.1.deb
```

---

## 🐳 Step 2: Updated Dockerfile with nsys

Create **`docker/Dockerfile.nsys`** (or update existing):

```dockerfile
# OCI OKE A10 (CUDA 12.1) - FULLY OFFLINE Distributed Training Benchmark with nsys
# ALL dependencies pre-installed, NO runtime downloads
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CUDA_HOME=/usr/local/cuda-12.1 \
    PATH=/usr/local/cuda-12.1/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH

# OFFLINE MODE: Disable all external network calls for ML libraries
ENV HF_DATASETS_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_OFFLINE=1 \
    DISABLE_TELEMETRY=1

# System dependencies (installed from base image mirrors)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-venv python3-pip python3-dev \
    git ca-certificates curl wget jq vim \
    build-essential libaio-dev ninja-build \
    # Additional dependencies for nsys
    libstdc++6 libgomp1 libnuma1 \
    && rm -rf /var/lib/apt/lists/*

# Python setup
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 && \
    python -m pip install --upgrade pip==23.3.1

# PyTorch with CUDA 12.1 support (pre-downloaded wheel, cached layer)
RUN pip install --no-cache-dir \
    torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 \
    --index-url https://download.pytorch.org/whl/cu121

# Distributed training frameworks (pre-installed, no runtime downloads)
RUN pip install --no-cache-dir \
    transformers==4.36.2 \
    accelerate==0.25.0 \
    datasets==2.16.1 \
    deepspeed==0.13.1 \
    peft==0.7.1

# Utilities and monitoring (all pre-installed)
RUN pip install --no-cache-dir \
    matplotlib==3.7.2 \
    pandas==2.0.3 \
    numpy==1.24.3 \
    pyyaml==6.0 \
    psutil==5.9.6 \
    pynvml==11.5.0 \
    gpustat==1.1 \
    tqdm==4.65.0

# ========================================
# NSIGHT SYSTEMS INSTALLATION (OFFLINE)
# ========================================

# Copy offline nsys package
COPY offline-packages/nsight-systems-cli-2024.6.1.deb /tmp/

# Install nsys
RUN dpkg -i /tmp/nsight-systems-cli-2024.6.1.deb || true && \
    apt-get update && \
    apt-get install -f -y && \
    rm /tmp/nsight-systems-cli-2024.6.1.deb && \
    rm -rf /var/lib/apt/lists/*

# Verify nsys installation
RUN nsys --version && \
    echo "✓ Nsight Systems installed successfully"

# Add nsys to PATH (should already be there, but ensure)
ENV PATH=/opt/nvidia/nsight-systems/2024.6.1/bin:$PATH

# ========================================
# APP STRUCTURE
# ========================================

WORKDIR /app

# Copy application code (custom TinyGPT model defined in code - NO external models)
COPY benchmarking/ /app/benchmarking/
COPY configs/ /app/configs/
COPY docker/entrypoint.sh /app/entrypoint.sh

# Copy profiling scripts
COPY scripts/profile_*.sh /app/scripts/

# Results and profiles directory
RUN mkdir -p /results /results/profiles && \
    chmod -R 777 /results && \
    chmod +x /app/entrypoint.sh && \
    chmod +x /app/scripts/*.sh

# NCCL defaults for OKE multi-node
ENV NCCL_DEBUG=INFO \
    NCCL_IB_DISABLE=1 \
    NCCL_P2P_DISABLE=0 \
    NCCL_SOCKET_IFNAME=eth0 \
    NCCL_ASYNC_ERROR_HANDLING=1 \
    TORCH_NCCL_BLOCKING_WAIT=1 \
    TORCH_DISTRIBUTED_DEBUG=DETAIL

# Nsys profiling defaults (can be overridden)
ENV ENABLE_PROFILING=0 \
    NSYS_OUTPUT_DIR=/results/profiles \
    NSYS_TRACE_OPTIONS="cuda,nvtx,osrt,cudnn,cublas"

# Verify offline mode at build time
RUN python -c "import torch; print(f'PyTorch {torch.__version__} with CUDA {torch.version.cuda}')" && \
    python -c "import deepspeed; print(f'DeepSpeed {deepspeed.__version__}')" && \
    python -c "import transformers; print(f'Transformers {transformers.__version__} (offline mode)')" && \
    nsys --version && \
    echo "✓ All dependencies verified - 100% offline ready with profiling support"

ENTRYPOINT ["/app/entrypoint.sh"]
```

---

## 🔧 Step 3: Update Entrypoint Script

Update **`docker/entrypoint.sh`** to support profiling mode:

```bash
#!/bin/bash
set -e

echo "========================================="
echo "  OCI OKE Distributed Training Benchmark"
echo "  with Nsight Systems Profiling Support"
echo "========================================="

# Environment info
echo "Node: $(hostname)"
echo "CUDA Version: $(nvcc --version | grep release)"
echo "PyTorch Version: $(python -c 'import torch; print(torch.__version__)')"
echo "GPUs Available: $(nvidia-smi --list-gpus | wc -l)"
echo "Profiling Enabled: ${ENABLE_PROFILING:-0}"

# Show NCCL configuration
echo ""
echo "NCCL Configuration:"
echo "  NCCL_DEBUG=${NCCL_DEBUG}"
echo "  NCCL_IB_DISABLE=${NCCL_IB_DISABLE}"
echo "  NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME}"

# Show nsys version
if command -v nsys &> /dev/null; then
    echo ""
    echo "Nsight Systems: $(nsys --version | head -1)"
fi

echo "========================================="
echo ""

# Check if profiling is enabled
if [ "${ENABLE_PROFILING}" == "1" ]; then
    echo "🔬 PROFILING MODE ENABLED"
    echo "Output directory: ${NSYS_OUTPUT_DIR}"
    echo "Trace options: ${NSYS_TRACE_OPTIONS}"
    echo ""

    # Create profile output directory
    mkdir -p ${NSYS_OUTPUT_DIR}

    # Determine profile output name
    STRATEGY=${STRATEGY:-unknown}
    WORLD_SIZE=${WORLD_SIZE:-1}
    RANK=${RANK:-0}
    PROFILE_NAME="${STRATEGY}_${WORLD_SIZE}gpu_rank${RANK}_$(date +%Y%m%d_%H%M%S)"

    echo "Profile output: ${NSYS_OUTPUT_DIR}/${PROFILE_NAME}.nsys-rep"
    echo ""

    # Run with nsys profiling
    exec nsys profile \
        --output=${NSYS_OUTPUT_DIR}/${PROFILE_NAME} \
        --trace=${NSYS_TRACE_OPTIONS} \
        --cuda-memory-usage=true \
        --gpu-metrics-device=all \
        --gpu-metrics-frequency=10000 \
        --sample=cpu \
        --cpuctxsw=true \
        --backtrace=dwarf \
        --force-overwrite=true \
        "$@"
else
    echo "🚀 NORMAL TRAINING MODE (no profiling)"
    echo ""

    # Run normally without profiling
    exec "$@"
fi
```

Make it executable:
```bash
chmod +x docker/entrypoint.sh
```

---

## 📝 Step 4: Create Profiling Launch Scripts

### Profile Script for Single Strategy

Create **`scripts/profile_single.sh`**:

```bash
#!/bin/bash
# Profile a single distributed training strategy with nsys

set -e

# Configuration
STRATEGY=${1:-"ddp"}           # ddp, fsdp, zero2, zero3
WORLD_SIZE=${2:-4}             # Number of GPUs
STEPS=${3:-50}                 # Training steps (fewer for profiling)
NAMESPACE=${4:-"bench"}

echo "============================================"
echo "  Profiling Distributed Training with nsys"
echo "============================================"
echo "Strategy: $STRATEGY"
echo "GPUs: $WORLD_SIZE"
echo "Steps: $STEPS"
echo "Namespace: $NAMESPACE"
echo "============================================"

# Determine config based on strategy
case $STRATEGY in
    "ddp")
        EXTRA_ARGS="--strategy ddp"
        ;;
    "fsdp")
        EXTRA_ARGS="--strategy fsdp"
        ;;
    "zero2")
        EXTRA_ARGS="--strategy deepspeed --deepspeed-config configs/deepspeed/zero2.json"
        ;;
    "zero3")
        EXTRA_ARGS="--strategy deepspeed --deepspeed-config configs/deepspeed/zero3.json"
        ;;
    *)
        echo "ERROR: Unknown strategy: $STRATEGY"
        echo "Valid: ddp, fsdp, zero2, zero3"
        exit 1
        ;;
esac

# Launch profiling job
echo ""
echo "Launching profiling job..."

./scripts/launch_multi.sh \
    --strategy $STRATEGY \
    --world-size $WORLD_SIZE \
    --steps $STEPS \
    --enable-profiling

echo ""
echo "✓ Profiling job launched!"
echo ""
echo "Monitor progress:"
echo "  kubectl logs -f bench-master-${STRATEGY}-${WORLD_SIZE}gpu -n ${NAMESPACE}"
echo ""
echo "After completion, download profiles:"
echo "  kubectl cp ${NAMESPACE}/bench-master-${STRATEGY}-${WORLD_SIZE}gpu:/results/profiles ./profiles/"
echo ""
```

### Profile All Strategies Script

Create **`scripts/profile_all_strategies.sh`**:

```bash
#!/bin/bash
# Profile all 4 distributed training strategies

set -e

WORLD_SIZE=${1:-4}
STEPS=${2:-50}

echo "============================================"
echo "  Profile All Distributed Training Strategies"
echo "============================================"
echo "GPUs per strategy: $WORLD_SIZE"
echo "Steps: $STEPS"
echo "============================================"

STRATEGIES=("ddp" "fsdp" "zero2" "zero3")

for strategy in "${STRATEGIES[@]}"; do
    echo ""
    echo "========================================"
    echo "Profiling: $strategy"
    echo "========================================"

    ./scripts/profile_single.sh $strategy $WORLD_SIZE $STEPS

    # Wait for job to complete before starting next
    echo "Waiting for ${strategy} to complete..."
    kubectl wait --for=condition=complete --timeout=600s \
        job/bench-master-${strategy}-${WORLD_SIZE}gpu -n bench || true

    echo "✓ ${strategy} profiling complete"

    # Small delay between jobs
    sleep 10
done

echo ""
echo "============================================"
echo "✓ ALL PROFILING COMPLETE"
echo "============================================"
echo ""
echo "Download all profiles:"
echo "  ./scripts/download_profiles.sh"
```

### Download Profiles Script

Create **`scripts/download_profiles.sh`**:

```bash
#!/bin/bash
# Download all nsys profiles from completed jobs

set -e

NAMESPACE="bench"
LOCAL_DIR="./results/profiles"

mkdir -p $LOCAL_DIR

echo "============================================"
echo "  Downloading nsys Profiles"
echo "============================================"

# Get all completed benchmark jobs
JOBS=$(kubectl get jobs -n $NAMESPACE -o name | grep "bench-master")

for job in $JOBS; do
    JOB_NAME=$(echo $job | cut -d'/' -f2)

    echo ""
    echo "Checking job: $JOB_NAME"

    # Get pod name from job
    POD=$(kubectl get pods -n $NAMESPACE -l job-name=$JOB_NAME -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || echo "")

    if [ -z "$POD" ]; then
        echo "  ⚠️  No pod found, skipping..."
        continue
    fi

    echo "  Pod: $POD"

    # Check if pod has profiles
    PROFILE_COUNT=$(kubectl exec -n $NAMESPACE $POD -- ls /results/profiles/*.nsys-rep 2>/dev/null | wc -l || echo "0")

    if [ "$PROFILE_COUNT" -gt "0" ]; then
        echo "  Found $PROFILE_COUNT profile(s)"

        # Copy profiles
        kubectl cp $NAMESPACE/$POD:/results/profiles $LOCAL_DIR/$JOB_NAME/ 2>/dev/null || {
            echo "  ⚠️  Failed to copy, trying individual files..."

            # Try copying individual files
            kubectl exec -n $NAMESPACE $POD -- ls /results/profiles/*.nsys-rep | while read profile; do
                BASENAME=$(basename $profile)
                kubectl cp $NAMESPACE/$POD:$profile $LOCAL_DIR/$JOB_NAME/$BASENAME
                echo "    ✓ Downloaded: $BASENAME"
            done
        }

        echo "  ✓ Downloaded to: $LOCAL_DIR/$JOB_NAME/"
    else
        echo "  ℹ️  No profiles found (profiling may not have been enabled)"
    fi
done

echo ""
echo "============================================"
echo "✓ DOWNLOAD COMPLETE"
echo "============================================"
echo ""
echo "Profiles saved to: $LOCAL_DIR/"
echo ""
ls -lh $LOCAL_DIR/
```

Make all scripts executable:
```bash
chmod +x scripts/profile_single.sh
chmod +x scripts/profile_all_strategies.sh
chmod +x scripts/download_profiles.sh
```

---

## 🚀 Step 5: Update launch_multi.sh to Support Profiling

Add profiling flag support to **`scripts/launch_multi.sh`**:

```bash
# Add to argument parsing section
ENABLE_PROFILING=0

while [[ $# -gt 0 ]]; do
    case $1 in
        --enable-profiling)
            ENABLE_PROFILING=1
            shift
            ;;
        # ... other arguments ...
    esac
done

# Add to job template generation (both master and worker)
# In the env section:
- name: ENABLE_PROFILING
  value: "${ENABLE_PROFILING}"
- name: NSYS_OUTPUT_DIR
  value: "/results/profiles"
- name: NSYS_TRACE_OPTIONS
  value: "cuda,nvtx,osrt,cudnn,cublas"
- name: STRATEGY
  value: "${STRATEGY}"
```

---

## 🏗️ Step 6: Build and Push Updated Image

```bash
# Navigate to docker directory
cd /Users/deepsoni/Oracle\ Content\ -\ Accounts/Oracle\ Content/Projects/CoE_initial/CoE_base/000-AICoE-Knowledgebase/001-customers/2025-lab/LLM-training/full-training/docker

# Ensure nsys package is downloaded
ls -lh offline-packages/nsight-systems-cli-2024.6.1.deb

# Build image with nsys
docker build -f Dockerfile.nsys -t llm-bench-nsys:latest .

# Tag for OCIR
REGION="<your-region>"  # e.g., eu-frankfurt-1
TENANCY="<your-tenancy>"
docker tag llm-bench-nsys:latest ${REGION}.ocir.io/${TENANCY}/llm-bench-nsys:latest

# Push to OCIR
docker push ${REGION}.ocir.io/${TENANCY}/llm-bench-nsys:latest
```

---

## 🔬 Step 7: Run Your First Profile

### Quick Test - Profile DDP on 2 GPUs

```bash
cd /Users/deepsoni/Oracle\ Content\ -\ Accounts/Oracle\ Content/Projects/CoE_initial/CoE_base/000-AICoE-Knowledgebase/001-customers/2025-lab/LLM-training/full-training

# Update image in launch script to use nsys image
# Edit scripts/launch_multi.sh and change image to: llm-bench-nsys:latest

# Launch profiling run
./scripts/profile_single.sh ddp 2 50

# Monitor
kubectl logs -f bench-master-ddp-2gpu -n bench

# Check for profile creation
kubectl exec -n bench bench-master-ddp-2gpu -- ls -lh /results/profiles/
```

### Profile All Strategies (4 GPUs)

```bash
# Profile all 4 strategies with 50 steps each
./scripts/profile_all_strategies.sh 4 50

# This will run:
# - DDP (4 GPU)
# - FSDP (4 GPU)
# - ZeRO-2 (4 GPU)
# - ZeRO-3 (4 GPU)
#
# Total time: ~10-15 minutes
```

### Download Profiles

```bash
# After all jobs complete
./scripts/download_profiles.sh

# Profiles will be in:
# results/profiles/bench-master-ddp-4gpu/
# results/profiles/bench-master-fsdp-4gpu/
# results/profiles/bench-master-zero2-4gpu/
# results/profiles/bench-master-zero3-4gpu/
```

---

## 📊 Step 8: Analyze Profiles

### Quick CLI Analysis

```bash
# Analyze NCCL overhead
nsys stats --report cuda_gpu_kern_sum \
    results/profiles/bench-master-zero2-4gpu/*.nsys-rep \
    | grep -i nccl

# Top 10 GPU kernels
nsys stats --report cuda_gpu_kern_sum \
    --format table \
    results/profiles/bench-master-zero2-4gpu/*.nsys-rep \
    | head -20

# NVTX ranges (if you added custom markers)
nsys stats --report nvtx_sum \
    results/profiles/bench-master-zero2-4gpu/*.nsys-rep
```

### Create Analysis Script

Create **`scripts/analyze_profiles.sh`**:

```bash
#!/bin/bash
# Analyze nsys profiles and generate comparison report

set -e

PROFILES_DIR="./results/profiles"
OUTPUT_DIR="./results/profile-analysis"

mkdir -p $OUTPUT_DIR

echo "============================================"
echo "  Analyzing nsys Profiles"
echo "============================================"

STRATEGIES=("ddp" "fsdp" "zero2" "zero3")
WORLD_SIZE=4

for strategy in "${STRATEGIES[@]}"; do
    PROFILE_DIR="$PROFILES_DIR/bench-master-${strategy}-${WORLD_SIZE}gpu"

    if [ ! -d "$PROFILE_DIR" ]; then
        echo "⚠️  No profiles found for $strategy, skipping..."
        continue
    fi

    echo ""
    echo "Analyzing: $strategy ($WORLD_SIZE GPU)"
    echo "========================================"

    # Find profile files
    PROFILE_FILES=$(find $PROFILE_DIR -name "*.nsys-rep" | head -1)

    if [ -z "$PROFILE_FILES" ]; then
        echo "  No .nsys-rep files found"
        continue
    fi

    echo "  Profile: $PROFILE_FILES"

    # Generate stats
    nsys stats --report cuda_gpu_kern_sum \
        --format csv \
        --output $OUTPUT_DIR \
        $PROFILE_FILES > /dev/null 2>&1

    # Extract NCCL info
    echo "  NCCL Communication:"
    nsys stats --report cuda_gpu_kern_sum \
        --format table \
        $PROFILE_FILES \
        | grep -i nccl \
        | head -5 || echo "    (no NCCL kernels found)"

    echo "  ✓ Analysis saved to: $OUTPUT_DIR/"
done

echo ""
echo "============================================"
echo "✓ ANALYSIS COMPLETE"
echo "============================================"
echo "CSV reports in: $OUTPUT_DIR/"
```

Make executable:
```bash
chmod +x scripts/analyze_profiles.sh
```

---

## 📈 Expected Profiling Results

### DDP (4 GPU) - Expected Metrics
- **NCCL Overhead:** 15-20%
- **Main NCCL Op:** `ncclKernel_AllReduce_RING_LL_Sum_float`
- **GPU Utilization:** 75-85%
- **Profile Size:** ~500 MB

### FSDP (4 GPU) - Expected Metrics
- **NCCL Overhead:** 25-30%
- **Main NCCL Ops:** `AllGather`, `ReduceScatter`
- **GPU Utilization:** 70-80%
- **Profile Size:** ~600 MB

### ZeRO-2 (4 GPU) - Expected Metrics
- **NCCL Overhead:** 18-22%
- **Main NCCL Ops:** `ReduceScatter`, `Broadcast`
- **GPU Utilization:** 75-85%
- **Profile Size:** ~550 MB
- **Why Faster:** Less AllGather overhead vs ZeRO-3

### ZeRO-3 (4 GPU) - Expected Metrics
- **NCCL Overhead:** 28-35%
- **Main NCCL Ops:** `AllGather`, `ReduceScatter`
- **GPU Utilization:** 65-75%
- **Profile Size:** ~650 MB
- **Why Slower:** More communication for param gathering

---

## 🎯 Quick Commands Summary

### Build with nsys
```bash
cd docker/
docker build -f Dockerfile.nsys -t llm-bench-nsys:latest .
docker push <region>.ocir.io/<tenancy>/llm-bench-nsys:latest
```

### Profile Single Strategy
```bash
./scripts/profile_single.sh zero2 4 50
```

### Profile All Strategies
```bash
./scripts/profile_all_strategies.sh 4 50
```

### Download Profiles
```bash
./scripts/download_profiles.sh
```

### Analyze Profiles
```bash
./scripts/analyze_profiles.sh
```

### View in GUI (Local Machine)
```bash
# Install nsys GUI on local machine (macOS)
brew install --cask nsight-systems

# Open profile
nsys-ui results/profiles/bench-master-zero2-4gpu/*.nsys-rep
```

---

## ✅ Checklist

- [ ] Download nsys package offline
- [ ] Update Dockerfile with nsys installation
- [ ] Update entrypoint.sh with profiling mode
- [ ] Create profiling launch scripts
- [ ] Update launch_multi.sh with --enable-profiling flag
- [ ] Build new Docker image
- [ ] Push to OCIR
- [ ] Update K8s manifests to use new image
- [ ] Run test profile (DDP 2 GPU)
- [ ] Profile all strategies (4 GPU)
- [ ] Download profiles
- [ ] Analyze with nsys stats
- [ ] View in nsys-ui GUI

---

## 🚨 Troubleshooting

### nsys not found
```bash
# Check installation
kubectl exec -n bench <pod> -- which nsys
kubectl exec -n bench <pod> -- nsys --version

# If not found, check Dockerfile build logs
```

### Profile not generated
```bash
# Check ENABLE_PROFILING environment variable
kubectl exec -n bench <pod> -- env | grep PROFILING

# Check profile directory
kubectl exec -n bench <pod> -- ls -lh /results/profiles/
```

### Profile file too large
```bash
# Reduce trace options
NSYS_TRACE_OPTIONS="cuda,nvtx"  # Remove cudnn,cublas,osrt

# Reduce steps
./scripts/profile_single.sh zero2 4 20  # Only 20 steps instead of 50
```

### Permission denied on /results/profiles
```bash
# Ensure directory is created with correct permissions (in Dockerfile)
RUN mkdir -p /results/profiles && chmod -R 777 /results/profiles
```

---

## 📝 Next Steps After Profiling

1. **Compare NCCL overhead** across all 4 strategies
2. **Identify bottleneck kernels** in each strategy
3. **Visualize timelines** in nsys-ui
4. **Create optimization recommendations**
5. **Document findings** in GitHub repo
6. **Share insights** on LinkedIn/Medium

---

**Time to First Profile:** 2-3 hours (including Docker rebuild)
**Time to Profile All Strategies:** 15-20 minutes
**Expected Profile Sizes:** 500-650 MB per strategy

Let's start profiling! 🚀
