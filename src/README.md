# NVIDIA Nsight Systems Profiling for Distributed LLM Training
### GPU Performance Analysis & Optimization for PyTorch DDP, FSDP, and DeepSpeed on Oracle Cloud Infrastructure

[![Platform: OCI OKE](https://img.shields.io/badge/Platform-OCI%20OKE-red)](https://www.oracle.com/cloud/compute/container-engine-kubernetes/)
[![GPU: NVIDIA A10](https://img.shields.io/badge/GPU-NVIDIA%20A10-76B900)](https://www.nvidia.com/en-us/data-center/products/a10-gpu/)
[![Profiler: Nsight Systems 2025.6.1](https://img.shields.io/badge/Profiler-Nsight%20Systems%202025.6.1-brightgreen)](https://developer.nvidia.com/nsight-systems)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## Table of Contents

- [Overview](#overview)
- [Why Nsight Systems for LLM Training?](#why-nsight-systems-for-llm-training)
- [Performance Results](#performance-results)
- [Timeline Analysis](#timeline-analysis)
- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [Profiling Results Deep Dive](#profiling-results-deep-dive)
- [Best Practices](#best-practices)
- [Troubleshooting](#troubleshooting)

---

## Overview

This repository provides a **production-ready framework for profiling distributed LLM training** using NVIDIA Nsight Systems on Oracle Kubernetes Engine (OKE). It enables deep GPU performance analysis to identify bottlenecks, optimize training throughput, and reduce costs.

### What This Framework Provides

- **GPU Timeline Visualization** - See exactly what your GPUs are doing during training
- **CUDA Kernel Analysis** - Identify slow kernels and optimization opportunities
- **NCCL Communication Profiling** - Understand distributed training overhead
- **Memory Usage Tracking** - Monitor GPU memory allocation patterns
- **CPU Thread Analysis** - Detect CPU bottlenecks affecting GPU utilization

### Supported Training Strategies

| Strategy | Description | Best For |
|----------|-------------|----------|
| **PyTorch DDP** | Distributed Data Parallel | Models that fit in single GPU |
| **PyTorch FSDP** | Fully Sharded Data Parallel | Large models with memory constraints |
| **DeepSpeed ZeRO-2** | Optimizer State + Gradient Sharding | Best throughput performance |
| **DeepSpeed ZeRO-3** | Full Model Sharding | Maximum memory efficiency |

---

## Why Nsight Systems for LLM Training?

### The Challenge

Training Large Language Models involves:
- **Complex GPU operations** - Thousands of CUDA kernels per training step
- **Multi-GPU communication** - NCCL all-reduce, all-gather operations
- **Memory pressure** - Managing 10-80GB of GPU memory efficiently
- **CPU-GPU synchronization** - Data loading, gradient computation coordination

### What Nsight Systems Reveals

| Hidden Issue | What Nsight Shows | Impact |
|--------------|-------------------|--------|
| **GPU Idle Time** | Gaps in kernel execution | 20-50% throughput loss |
| **Memory Thrashing** | Allocation/deallocation patterns | OOM errors, slowdowns |
| **NCCL Bottlenecks** | Communication wait times | Poor scaling efficiency |
| **JIT Compilation** | Runtime kernel compilation | Long startup times |
| **CPU Blocking** | Thread synchronization waits | Underutilized GPUs |

### Business Value

- **Reduce training costs by 30-50%** through optimization
- **Identify performance issues** before production deployment
- **Make data-driven decisions** about strategy selection
- **Debug distributed training** issues with visual timelines

---

## Performance Results

### Benchmark Summary (2-GPU Configuration)

| Strategy | Tokens/sec | Step Time | Peak VRAM | Winner |
|----------|------------|-----------|-----------|--------|
| DDP | 8,369 | 0.489s | 13.97 GB | |
| FSDP | 6,771 | 0.605s | 12.54 GB | |
| **ZeRO-2** | **10,999** | **0.372s** | 11.30 GB | **Best Throughput** |
| ZeRO-3 | 10,560 | 0.388s | **10.62 GB** | **Best Memory** |

### 4-GPU Scaling Results

| Strategy | Tokens/sec | Scaling Efficiency | Notes |
|----------|------------|-------------------|-------|
| DDP | 12,220 | 36.5% | Simple, reliable |
| FSDP | 9,424 | 34.8% | Memory efficient |
| **ZeRO-2** | **18,147** | **41.2%** | Best scaling |
| ZeRO-3 | 15,977 | 37.8% | Largest models |

### Visual Performance Comparison

#### Throughput (Tokens/Second)
![Throughput Comparison](images/benchmarks/tokens_per_sec_vs_gpu.png)

**Key Insight:** ZeRO-2 achieves 48% higher throughput than DDP at 4 GPUs, making it the optimal choice for production training when models fit in memory.

#### Step Time Latency
![Step Time Comparison](images/benchmarks/step_time_vs_gpu.png)

**Key Insight:** ZeRO-2 maintains sub-0.4s step times even at scale, while FSDP degrades to 0.87s due to communication overhead.

#### Scaling Efficiency
![Scaling Efficiency](images/benchmarks/scaling_efficiency.png)

**Key Insight:** All strategies show degradation from 2→4 GPUs due to network communication, but ZeRO-2's gradient-only sharding minimizes this penalty.

---

## Timeline Analysis

### Understanding Nsight Systems Timelines

Nsight Systems captures detailed execution traces showing:
- **CUDA API calls** (red blocks) - GPU kernel launches
- **Memory operations** (green bars) - Allocations and transfers
- **NCCL communication** (brown blocks) - Distributed operations
- **CPU threads** (various colors) - Python, compiler processes

### DDP Timeline Analysis

![DDP Timeline](images/timelines/ddp_ws2.png)

**Observations:**
- **Clean, regular pattern** - Consistent kernel execution every ~0.5s
- **Dual stream utilization** - 54.6% Stream 13, 45.4% Default stream
- **Minimal NCCL overhead** - 22.85% CPU time on communication
- **Stable memory** - 13.8 GB plateau after initialization

**Why DDP is Efficient:**
- No parameter sharding overhead
- Simple all-reduce for gradients
- Predictable execution pattern

---

### FSDP Timeline Analysis

![FSDP Timeline](images/timelines/fsdp_ws2.png)

**Observations:**
- **Higher NCCL activity** - 26.34% CPU time on communication (vs 22.85% for DDP)
- **Parameter gather operations** - Additional communication before each layer
- **Lower memory footprint** - ~3.4 GB shown at capture point
- **Two active worker threads** - More complex execution model

**Why FSDP is Slower:**
- Parameter all-gather before forward pass
- Gradient reduce-scatter after backward pass
- More communication rounds per step

---

### ZeRO-2 Timeline Analysis

![ZeRO-2 Timeline](images/timelines/zero2-ws2.png)

**Observations:**
- **JIT Compilation Phase (0-42s)** - cc1plus compiler at 32.35% CPU
- **waitpid Blocking (42-64s)** - Main thread waiting for compilation
- **Training Execution (64-80s)** - Actual GPU kernel execution
- **Balanced stream usage** - 49.4% Default, 48.3% Stream 13

**Key Finding - JIT Overhead:**
```
Compilation Breakdown:
├── fused_adam_frontend.cpp  32.35% CPU (cc1plus)
├── multi_tensor_adam.cu     10.21% CPU (cudafe++)
├── CUDA PTX generation      10.10% CPU (cicc)
└── Linking fused_adam.so     0.49% CPU (ld)
```

**Solution:** Pre-compile DeepSpeed kernels to eliminate 30-40 second startup overhead:
```bash
DS_BUILD_FUSED_ADAM=1 pip install deepspeed
```

---

### ZeRO-3 Timeline Analysis

![ZeRO-3 Timeline](images/timelines/zero3_ws2.png)

**Observations:**
- **Extended JIT phase** - ~70 seconds for NVTX injection
- **Dual NCCL Progress threads** - More complex communication
- **Low initial memory** - 2.0 GB, grows during training
- **170K NVTX events** - Most detailed tracing

**Why ZeRO-3 is Slowest:**
- Full parameter sharding requires all-gather for every layer
- Most communication overhead but minimum memory usage
- Best for models that don't fit with other strategies

---

## Quick Start

### Prerequisites

- OKE cluster with GPU nodes (NVIDIA A10/A100/H100)
- `kubectl` configured for your cluster
- Docker installed
- OCIR credentials

### 1. Clone and Configure

```bash
git clone https://github.com/your-repo/nsys-llm-profiling.git
cd nsys-llm-profiling

# Update OCIR details in scripts/push.sh
REGISTRY="fra.ocir.io"
NAMESPACE="your-namespace"
```

### 2. Build Docker Image with Nsight Systems

```bash
# Build the image (includes nsys 2025.6.1)
./scripts/build.sh

# Push to OCIR
docker login fra.ocir.io
./scripts/push.sh
```

### 3. Deploy Kubernetes Resources

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/serviceaccount.yaml
kubectl apply -f k8s/service-master.yaml
```

### 4. Run Profiling

```bash
# Profile all strategies with nsys
ENABLE_PROFILING=1 ./scripts/launch_multi.sh

# Or profile a single strategy
kubectl apply -f k8s/job-master.template.yaml  # After variable substitution
```

### 5. Collect Results

```bash
# Copy profiles from pods
kubectl cp bench/<master-pod>:/results/profiles/ ./profiles/

# Open in Nsight Systems GUI
nsys-ui profiles/ddp_ws2_rank0_*.nsys-rep
```

---

## Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    Oracle Cloud Infrastructure                  │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │              Oracle Kubernetes Engine (OKE)                │ │
│  │                                                            │ │
│  │  ┌──────────────┐  ┌──────────────┐                       │ │
│  │  │   Node 1     │  │   Node 2     │                       │ │
│  │  │ NVIDIA A10   │  │ NVIDIA A10   │                       │ │
│  │  │   (24GB)     │  │   (24GB)     │                       │ │
│  │  │              │  │              │                       │ │
│  │  │ ┌──────────┐ │  │ ┌──────────┐ │                       │ │
│  │  │ │ Master   │ │  │ │  Worker  │ │                       │ │
│  │  │ │ + nsys   │ │  │ │   Pod    │ │                       │ │
│  │  │ │ profiler │ │  │ │          │ │                       │ │
│  │  │ └──────────┘ │  │ └──────────┘ │                       │ │
│  │  └──────────────┘  └──────────────┘                       │ │
│  │                         │                                  │ │
│  │         NCCL Communication (ens3)                         │ │
│  └────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

### Profiling Command

The entrypoint automatically wraps training with nsys when `ENABLE_PROFILING=1`:

```bash
nsys profile \
    --output=/results/profiles/${STRATEGY}_ws${WORLD_SIZE}_rank${RANK}_$(date +%Y%m%d_%H%M%S) \
    --trace=cuda,nvtx,osrt,cudnn,cublas \
    --cuda-memory-usage=true \
    --sample=cpu \
    --cpuctxsw=process-tree \
    --force-overwrite=true \
    python -u train_harness.py [args]
```

### Trace Options Explained

| Option | Purpose | Output |
|--------|---------|--------|
| `cuda` | CUDA API and kernel execution | Kernel timelines, memory ops |
| `nvtx` | NVIDIA Tools Extension markers | Training step boundaries |
| `osrt` | OS runtime library calls | Thread synchronization |
| `cudnn` | cuDNN operations | Convolution, batch norm |
| `cublas` | cuBLAS operations | Matrix operations |
| `--cuda-memory-usage` | GPU memory tracking | Allocation patterns |

---

## Profiling Results Deep Dive

### Session Statistics Comparison

| Metric | DDP | FSDP | ZeRO-2 | ZeRO-3 |
|--------|-----|------|--------|--------|
| **Duration** | 24.98s | 29.73s | 83.44s | 120.51s |
| **Total Events** | 513K | 569K | 447K | 1,054K |
| **CUDA Events** | 160K | 199K | - | 305K |
| **NVTX Events** | 2.2K | 198 | - | 171K |
| **Threads** | 55 | 55 | 135 | 135 |
| **Report Size** | 8.55 MiB | 9.65 MiB | 7.54 MiB | 17.93 MiB |

### Thread Activity Analysis

#### DDP Thread Distribution
```
python (main)      ████████████████████████████████  62.23%
NCCL Progress 0    █████████████████                  22.85%
python (worker)    ████████                           13.99%
Other threads      █                                   0.93%
```

#### ZeRO-2 Thread Distribution (with JIT)
```
cc1plus (compiler) ████████████████████████████████  32.35%
python (main)      ████████████████████████████      29.32%
cudafe++           ██████████                        10.21%
cicc               ██████████                        10.10%
cc1plus (2nd)      ███████                            6.67%
NCCL Progress 0    █████                              4.74%
```

### GPU Stream Utilization

| Strategy | Primary Stream | Secondary Stream | Pattern |
|----------|---------------|-----------------|---------|
| DDP | 54.6% | 45.4% | Balanced dual-stream |
| FSDP | 58.5% | 40.2% | Primary-heavy |
| ZeRO-2 | 49.4% | 48.3% | Well-balanced |
| ZeRO-3 | 48.0% | 25.4% | Multiple streams |

---

## Best Practices

### 1. Strategy Selection Guide

```
Model Size < 1B params    → Use DDP (simplest, fastest)
Model Size 1-10B params   → Use ZeRO-2 (best throughput)
Model Size 10-30B params  → Use ZeRO-3 (memory efficient)
Model Size > 30B params   → Use ZeRO-3 + CPU Offload
```

### 2. Eliminate JIT Compilation Overhead

For DeepSpeed, pre-compile kernels at image build time:

```dockerfile
# In Dockerfile
ENV DS_BUILD_FUSED_ADAM=1
ENV DS_BUILD_CPU_ADAM=1
RUN pip install deepspeed --global-option="build_ext"
```

### 3. Optimize NCCL Configuration

For OCI A10 nodes:
```yaml
env:
  - name: NCCL_SOCKET_IFNAME
    value: "ens3"           # OKE network interface
  - name: NCCL_IB_DISABLE
    value: "1"              # No InfiniBand on A10 VMs
  - name: NCCL_DEBUG
    value: "WARN"           # INFO for debugging
```

For A100/H100 with RDMA:
```yaml
env:
  - name: NCCL_SOCKET_IFNAME
    value: "ib0"            # InfiniBand interface
  - name: NCCL_IB_DISABLE
    value: "0"              # Enable RDMA
  - name: NCCL_NET_GDR_LEVEL
    value: "5"              # GPU Direct RDMA
```

### 4. Profile Analysis Workflow

1. **Identify bottlenecks** - Look for GPU idle time (gaps in kernel execution)
2. **Check memory patterns** - Watch for allocation spikes causing fragmentation
3. **Analyze NCCL** - Measure communication vs compute ratio
4. **Verify CPU utilization** - Ensure data loading isn't blocking GPUs

---

## Troubleshooting

### Common Issues

#### "Sampling data cannot be collected"
```
Error: Unable to allocate enough memory for collection buffers
```
**Solution:** Reduce concurrent profiling sessions or decrease sampling rate.

#### "CUDA hardware tracing not supported"
```
Info: A legacy (software instrumented) trace was collected instead
```
**Solution:** This is expected on some GPU configurations. Software tracing is still accurate for most use cases.

#### JIT Compilation Taking Too Long
```
Building extension module fused_adam...
Time to load fused_adam op: 25.89 seconds
```
**Solution:** Pre-compile kernels as shown in Best Practices section.

#### Pod Completes Before Profile Copy
```
error: cannot exec into a completed pod
```
**Solution:** The job template includes a 300-second sleep after profiling to allow file copying.

### Debugging Commands

```bash
# Check pod status
kubectl get pods -n bench -l strategy=zero2

# Stream logs
kubectl logs -f -n bench <pod-name>

# Copy profiles before pod terminates
kubectl cp bench/<pod-name>:/results/profiles/ ./profiles/

# View profile in terminal
nsys stats <profile>.nsys-rep
```

---

## File Structure

```
nsys-git-repo/
├── README.md                      # This file
├── docker/
│   ├── Dockerfile                 # Nsight Systems enabled image
│   ├── entrypoint.sh              # Auto-profiling entrypoint
│   └── NSYS_SETUP_GUIDE.md        # Detailed setup instructions
├── k8s/
│   ├── namespace.yaml             # Kubernetes namespace
│   ├── serviceaccount.yaml        # RBAC configuration
│   ├── service-master.yaml        # Headless service for discovery
│   ├── job-master.template.yaml   # Master job with profiling
│   └── job-workers.template.yaml  # Worker job template
├── scripts/
│   ├── build.sh                   # Build Docker image
│   ├── push.sh                    # Push to OCIR
│   ├── launch_multi.sh            # Launch distributed training
│   ├── run_all_profiles.sh        # Profile all strategies
│   └── collect_results.sh         # Extract results from logs
├── configs/
│   ├── deepspeed/
│   │   ├── zero2.json             # ZeRO Stage 2 config
│   │   └── zero3.json             # ZeRO Stage 3 config
│   └── fsdp/
│       └── fsdp_config.yaml       # FSDP configuration
├── benchmarking/
│   └── train_harness.py           # Training script with metrics
├── results/
│   └── profiles/                  # Captured nsys profiles
│       ├── ddp-ws2/
│       ├── fsdp-ws2/
│       ├── zero2-ws2/
│       └── zero3-ws2/
└── images/
    ├── timelines/                 # Nsight Systems screenshots
    │   ├── ddp_ws2.png
    │   ├── fsdp_ws2.png
    │   ├── zero2-ws2.png
    │   └── zero3_ws2.png
    └── benchmarks/                # Performance charts
        ├── tokens_per_sec_vs_gpu.png
        ├── step_time_vs_gpu.png
        └── scaling_efficiency.png
```

---

## Hardware Configuration

### Test Environment

| Component | Specification |
|-----------|---------------|
| **GPU** | NVIDIA A10 (GA102, 72 SMs) |
| **GPU Memory** | 22.06 GiB GDDR6 |
| **Memory Bandwidth** | 558.88 GiB/s |
| **CPU** | Intel Xeon Platinum 8358 @ 2.60GHz |
| **Platform** | Ubuntu 22.04.3 LTS on OKE |
| **CUDA** | 12.1.1 |
| **NVIDIA Driver** | 580.82.07 |
| **Nsight Systems** | 2025.6.1.190 |

### Profiling Configuration

```yaml
Training:
  Model: TinyGPT (236M parameters)
  Sequence Length: 2,048 tokens
  Per-Device Batch: 1
  Gradient Accumulation: 4
  Steps: 30 (+ 5 warmup)
  Precision: BF16

Profiling:
  Traces: cuda, nvtx, osrt, cudnn, cublas
  CPU Sampling: On
  Memory Tracking: On
  Context Switches: process-tree
```

---

## Acknowledgments

- **Oracle Cloud Infrastructure** - Platform and GPU resources
- **NVIDIA** - Nsight Systems profiler and A10 GPUs
- **PyTorch Team** - DDP and FSDP implementations
- **Microsoft DeepSpeed** - ZeRO optimization framework

---

## License

MIT License - See [LICENSE](LICENSE) for details.

---

**Built with insights from Oracle AI CoE | Powered by OCI OKE | Profiled with NVIDIA Nsight Systems**
