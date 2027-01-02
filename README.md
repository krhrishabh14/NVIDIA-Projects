# 20 Project Ideas for NVIDIA-Style Roles

A study list of 20 project ideas in CUDA, edge AI, LLM infrastructure, hardware design and graphics.

> **These are ideas, not 20 finished projects.** This repository has no code. See [Project links](#project-links) for each idea's repository and how far along it is.

## Table of Contents

- [Project links](#project-links)
- [Category 1: Low-Level CUDA & GPU Acceleration](#category-1-low-level-cuda--gpu-acceleration)
- [Category 2: Real-Time AI, Computer Vision & Edge Systems](#category-2-real-time-ai-computer-vision--edge-systems)
- [Category 3: Machine Learning Infrastructure & LLM Inference](#category-3-machine-learning-infrastructure--llm-inference)
- [Category 4: Hardware Description, ASIC & Computer Architecture](#category-4-hardware-description-asic--computer-architecture)
- [Category 5: High-Performance Graphics, Digital Twins & Systems](#category-5-high-performance-graphics-digital-twins--systems)
- [Skills Summary & Tech Stack Matrix](#skills-summary--tech-stack-matrix)

---

## Project links

Every idea has a related repository, but most are not built yet: **6 are working, 13 are design write-ups without code, and 1 is an empty scaffold.** They do not cover every feature listed below.

| # | Project | Repository | Status |
| --- | --- | --- | --- |
| 1 | [Custom Matrix Multiplication Kernel using CUDA & CUTLASS](#project-1-custom-matrix-multiplication-kernel-using-cuda--cutlass) | [CUDA Matrix & Image Processing Library](https://github.com/krhrishabh14/High-Performance-CUDA-Accelerated-Matrix-Image-Processing-Library) | Working, with benchmarks. Does not use CUTLASS |
| 2 | [GPU-Accelerated Parallel Graph Processing Engine](#project-2-gpu-accelerated-parallel-graph-processing-engine) | [CUDA Graph Processing Engine](https://github.com/krhrishabh14/CUDA-Graph-Processing-Engine) | Design only |
| 3 | [Custom Memory Allocator for Heterogeneous Computing](#project-3-custom-memory-allocator-for-heterogeneous-computing) | [CUDA Memory Pool Allocator](https://github.com/krhrishabh14/CUDA-Memory-Pool-Allocator) | Working, with benchmarks |
| 4 | [CUDA-Based Ray-Tracing Pipeline](#project-4-cuda-based-ray-tracing-pipeline) | [CUDA Path Tracer](https://github.com/krhrishabh14/CUDA-Path-Tracer) | Design only |
| 5 | [TensorRT Optimized Multi-Stream Video Pipeline](#project-5-tensorrt-optimized-multi-stream-video-pipeline) | [Edge Vision Pipeline for Jetson](https://github.com/krhrishabh14/Low-Latency-Edge-Vision-Pipeline-on-Jetson-Nano-Orin) | Working with one video stream on a laptop GPU |
| 6 | [Jetson Edge AI Monitoring System with Isaac ROS](#project-6-jetson-edge-ai-monitoring-system-with-isaac-ros) | [Edge Vision Pipeline design](https://github.com/krhrishabh14/Real-Time-Edge-AI-Vision-Pipeline-NVIDIA-Jetson-C-) | Design only. Does not cover Isaac ROS |
| 7 | [Real-Time Human Pose Estimation & Gesture Controller](#project-7-real-time-human-pose-estimation--gesture-controller) | [Real-Time Pose and Gesture Controller](https://github.com/krhrishabh14/Real-Time-Pose-and-Gesture-Controller) | Design only |
| 8 | [Autonomous Navigation Agent with NVIDIA Omniverse / Isaac Sim](#project-8-autonomous-navigation-agent-with-nvidia-omniverse--isaac-sim) | [Robot Navigation in Isaac Sim](https://github.com/krhrishabh14/Isaac-Sim-Robot-Navigation) | Design only |
| 9 | [Custom LLM Inference Engine with FlashAttention](#project-9-custom-llm-inference-engine-with-flashattention) | [CUDA LLM Inference Engine](https://github.com/krhrishabh14/CUDA-LLM-Inference-Engine) | Design only |
| 10 | [Enterprise Multimodal RAG Pipeline using NVIDIA NIM](#project-10-enterprise-multimodal-rag-pipeline-using-nvidia-nim) | [Hybrid Graph + Vector RAG Engine](https://github.com/krhrishabh14/Hybrid-Graph-Vector-RAG-Engine-with-Automated-Evaluation-LLM-Backend) | Empty scaffold. Does not cover NVIDIA NIM |
| 11 | [Multi-GPU Distributed Fine-Tuning Pipeline](#project-11-multi-gpu-distributed-fine-tuning-pipeline) | [Multi-GPU Fine-Tuning Pipeline](https://github.com/krhrishabh14/Multi-GPU-Fine-Tuning-Pipeline) | Design only |
| 12 | [High-Performance Distributed Key-Value Store (RAPIDS / cuDF)](#project-12-high-performance-distributed-key-value-store-rapids--cudf) | [GPU Key-Value Store](https://github.com/krhrishabh14/GPU-Key-Value-Store) | Design only |
| 13 | [Verilog/SystemVerilog RISC-V CPU Core](#project-13-verilogsystemverilog-risc-v-cpu-core) | [RISC-V with Vector Unit](https://github.com/krhrishabh14/RISC-V-Microprocessor-with-Custom-Vector-Processing-Unit-VPU-) | Working in simulation, not synthesized |
| 14 | [Hardware Accelerator for Neural Networks (NVDLA-style)](#project-14-hardware-accelerator-for-neural-networks-nvdla-style) | [Fixed-Point Matrix Accelerator](https://github.com/krhrishabh14/Fixed-Point-Matrix-Multiplication-Accelerator-on-FPGA-RTL-Verilog-) | Design only |
| 15 | [PCIe / AXI Bus Protocol Controller](#project-15-pcie--axi-bus-protocol-controller) | [AXI4-Lite Memory Controller](https://github.com/krhrishabh14/AXI4-Lite-Compliant-Custom-Memory-Controller-Interconnect-SystemVerilog-) | Design only. Does not cover PCIe |
| 16 | [GPU Functional Simulator](#project-16-gpu-functional-simulator) | [GPU Functional Simulator](https://github.com/krhrishabh14/GPU-Functional-Simulator) | Working, with estimated timing |
| 17 | [Physically-Based Rendering (PBR) Engine with OpenUSD](#project-17-physically-based-rendering-pbr-engine-with-openusd) | [OpenUSD PBR Renderer](https://github.com/krhrishabh14/OpenUSD-PBR-Renderer) | Design only |
| 18 | [Digital Twin Factory Floor Simulation](#project-18-digital-twin-factory-floor-simulation) | [Digital Twin Factory Simulation](https://github.com/krhrishabh14/Digital-Twin-Factory-Simulation) | Design only |
| 19 | [High-Speed Network Packet Processor (DPDK / RDMA)](#project-19-high-speed-network-packet-processor-dpdk--rdma) | [High-Speed Packet Processor](https://github.com/krhrishabh14/High-Speed-Packet-Processor) | Design only |
| 20 | [Linux Kernel Driver for a PCIe Virtual Device](#project-20-linux-kernel-driver-for-a-pcie-virtual-device) | [Linux Character Device Driver](https://github.com/krhrishabh14/Custom-Linux-Kernel-Module-PCIe-Char-Device-Driver) | Working, tested in QEMU |

---

## Category 1: Low-Level CUDA & GPU Acceleration

### Project 1: Custom Matrix Multiplication Kernel using CUDA & CUTLASS
- *Repository:* [CUDA Matrix & Image Processing Library](https://github.com/krhrishabh14/High-Performance-CUDA-Accelerated-Matrix-Image-Processing-Library) (working, with benchmarks. Does not use CUTLASS)
- *Goal:* Write GEMM kernels in CUDA, moving from a naive version to tiling, shared memory and Tensor Cores with CUTLASS.
- *Key Features:* Tiled GEMM with shared memory, double buffering / software pipelining, warp-level matrix operations (WMMA), CUTLASS integration.
- *Skills needed:* CUDA C++, Modern C++20, GPU Architecture (SMs, Warps, Shared Memory, Tensor Cores), CUTLASS Library, Memory Alignment & Coalescing, Nsight Compute / Nsight Systems profiling.

### Project 2: GPU-Accelerated Parallel Graph Processing Engine
- *Repository:* [CUDA Graph Processing Engine](https://github.com/krhrishabh14/CUDA-Graph-Processing-Engine) (design only)
- *Goal:* Write a CUDA graph engine for PageRank, breadth-first search and shortest path on large graphs.
- *Key Features:* Compressed Sparse Row (CSR) graph storage layout, warp-centric and thread-centric workload balancing, atomic memory operations optimization, unified memory prefetching.
- *Skills needed:* Parallel Graph Algorithms, CUDA C++, Memory Coalescing, Lock-free Synchronization, CUDA Atomics, Load Balancing.

### Project 3: Custom Memory Allocator for Heterogeneous Computing
- *Repository:* [CUDA Memory Pool Allocator](https://github.com/krhrishabh14/CUDA-Memory-Pool-Allocator) (working, with benchmarks)
- *Goal:* Write a memory manager for host and GPU memory that reduces allocation overhead and fragmentation.
- *Key Features:* Free-list & pool allocation strategies, pinned host memory management, asynchronous CUDA stream allocations (`cudaMallocAsync`), page-locked memory page caching.
- *Skills needed:* C++ Memory Management, Heterogeneous Memory Models, CUDA Driver & Runtime API, PCIe Host-Device Transfer Bandwidth Optimization.

### Project 4: CUDA-Based Ray-Tracing Pipeline
- *Repository:* [CUDA Path Tracer](https://github.com/krhrishabh14/CUDA-Path-Tracer) (design only)
- *Goal:* Write a real-time ray tracer in CUDA with reflections, refractions and BVH traversal.
- *Key Features:* BVH tree construction and parallel stackless traversal, OptiX / OptiX-style ray intersection kernels, custom BSDF material shaders, Monte Carlo path tracing.
- *Skills needed:* CUDA C++, Computer Graphics, Ray-Tracing Principles, Acceleration Structures (BVH), Spatial Partitioning, OptiX SDK.

---

## Category 2: Real-Time AI, Computer Vision & Edge Systems

### Project 5: TensorRT Optimized Multi-Stream Video Pipeline
- *Repository:* [Edge Vision Pipeline for Jetson](https://github.com/krhrishabh14/Low-Latency-Edge-Vision-Pipeline-on-Jetson-Nano-Orin) (working with one video stream on a laptop GPU)
- *Goal:* Build a video analytics engine that decodes and runs inference on 16 or more HD RTSP streams at once.
- *Key Features:* DeepStream-style pipeline, ONNX model parsing, FP16/INT8 post-training quantization with calibration, zero-copy CUDA IPC memory sharing.
- *Skills needed:* NVIDIA TensorRT, DeepStream SDK, GStreamer, Video Decoders (NVDEC/NVENC), INT8 Quantization, C++ / Python API.

### Project 6: Jetson Edge AI Monitoring System with Isaac ROS
- *Repository:* [Edge Vision Pipeline design](https://github.com/krhrishabh14/Real-Time-Edge-AI-Vision-Pipeline-NVIDIA-Jetson-C-) (design only. Does not cover Isaac ROS)
- *Goal:* Build a monitoring system on Jetson Orin using Isaac ROS nodes.
- *Key Features:* Hardware-accelerated image processing (NVMM), ROS 2 Humble workspace, real-time object detection and tracking, power/thermal throttling management.
- *Skills needed:* Embedded Linux, NVIDIA Jetson SDK (JetPack), ROS 2, Isaac ROS, Hardware Acceleration, Edge AI, Docker containerization.

### Project 7: Real-Time Human Pose Estimation & Gesture Controller
- *Repository:* [Real-Time Pose and Gesture Controller](https://github.com/krhrishabh14/Real-Time-Pose-and-Gesture-Controller) (design only)
- *Goal:* Build a pose estimation and gesture engine that controls a computer from a live camera.
- *Key Features:* Lightweight pose estimation neural networks optimized with TensorRT, CUDA keypoint extraction kernels, spatial-temporal gesture tracking logic.
- *Skills needed:* Computer Vision, TensorRT, OpenCV, MediaPipe / OpenPose, CUDA Kernel Acceleration, Real-time Multithreading.

### Project 8: Autonomous Navigation Agent with NVIDIA Omniverse / Isaac Sim
- *Repository:* [Robot Navigation in Isaac Sim](https://github.com/krhrishabh14/Isaac-Sim-Robot-Navigation) (design only)
- *Goal:* Simulate a mobile robot in Isaac Sim, using synthetic data and domain randomization for training.
- *Key Features:* Photorealistic 3D environment creation, PhysX engine integration, ROS 2 navigation bridge (Nav2), synthetic dataset generator for obstacle avoidance.
- *Skills needed:* NVIDIA Isaac Sim, Omniverse Kit, Python API, ROS 2 Nav2, Robotics Kinematics, Synthetic Data Generation (SDG).

---

## Category 3: Machine Learning Infrastructure & LLM Inference

### Project 9: Custom LLM Inference Engine with FlashAttention
- *Repository:* [CUDA LLM Inference Engine](https://github.com/krhrishabh14/CUDA-LLM-Inference-Engine) (design only)
- *Goal:* Write a C++/CUDA LLM inference engine with FlashAttention-2 and KV caching.
- *Key Features:* Custom FlashAttention CUDA kernel, paged KV-cache management, FP16/BF16 matrix multiplication, token streaming generator, dynamic batching.
- *Skills needed:* Transformer Architecture, CUDA C++, FlashAttention, Memory Bandwidth Optimization, C++ Multi-threading, PyTorch C++ Extensions (LibTorch).

### Project 10: Enterprise Multimodal RAG Pipeline using NVIDIA NIM
- *Repository:* [Hybrid Graph + Vector RAG Engine](https://github.com/krhrishabh14/Hybrid-Graph-Vector-RAG-Engine-with-Automated-Evaluation-LLM-Backend) (empty scaffold. Does not cover NVIDIA NIM)
- *Goal:* Build a RAG system over text, PDFs and images using NVIDIA NIM microservices.
- *Key Features:* NVIDIA NeMo Retriever integration, vector database indexing (Milvus/Faiss), GPU-accelerated embeddings, LLM orchestration via NVIDIA NIM endpoints.
- *Skills needed:* NVIDIA NIM, NeMo Framework, Vector Databases (Milvus/Qdrant), Python, FastAPI, RAG Architecture, LangChain/LlamaIndex.

### Project 11: Multi-GPU Distributed Fine-Tuning Pipeline
- *Repository:* [Multi-GPU Fine-Tuning Pipeline](https://github.com/krhrishabh14/Multi-GPU-Fine-Tuning-Pipeline) (design only)
- *Goal:* Build a pipeline that fine-tunes large models across several GPUs and nodes.
- *Key Features:* Megatron-LM and DeepSpeed integration, Tensor Parallelism (TP), Pipeline Parallelism (PP), Data Parallelism (DP), NCCL inter-GPU communication tuning.
- *Skills needed:* PyTorch Distributed (`torch.distributed`), NCCL, Megatron-LM, DeepSpeed, Slurm Cluster Management, Multi-GPU / Multi-Node Networking.

### Project 12: High-Performance Distributed Key-Value Store (RAPIDS / cuDF)
- *Repository:* [GPU Key-Value Store](https://github.com/krhrishabh14/GPU-Key-Value-Store) (design only)
- *Goal:* Build a GPU-accelerated key-value and analytics engine with RAPIDS cuDF and UCX.
- *Key Features:* Zero-copy GPU memory transfers, NVLink and InfiniBand direct communication (GPUDirect RDMA), high-speed parallel table filtering and joins.
- *Skills needed:* RAPIDS cuDF, UCX/UCX-Py, GPUDirect Storage/RDMA, C++, Python, GPU Memory Management.

---

## Category 4: Hardware Description, ASIC & Computer Architecture

### Project 13: Verilog/SystemVerilog RISC-V CPU Core
- *Repository:* [RISC-V with Vector Unit](https://github.com/krhrishabh14/RISC-V-Microprocessor-with-Custom-Vector-Processing-Unit-VPU-) (working in simulation, not synthesized)
- *Goal:* Design and synthesize a 5-stage RV32I core with hazard detection and forwarding.
- *Key Features:* Standard 5-stage pipeline (IF, ID, EX, MEM, WB), branch prediction unit, forwarding/stalling mechanism, SystemVerilog testbenches with UVM.
- *Skills needed:* SystemVerilog / Verilog, Computer Architecture, Digital Logic Design, RISC-V ISA, ModelSim/Icarus Verilog, EDA Synthesis Tools.

### Project 14: Hardware Accelerator for Neural Networks (NVDLA-style)
- *Repository:* [Fixed-Point Matrix Accelerator](https://github.com/krhrishabh14/Fixed-Point-Matrix-Multiplication-Accelerator-on-FPGA-RTL-Verilog-) (design only)
- *Goal:* Design an NVDLA-style accelerator for 2D convolution and matrix operations.
- *Key Features:* Systolic array architecture, weight/activation buffers, configurable precision support (INT8/FP16), AXI4 bus interface integration.
- *Skills needed:* Hardware Description Languages (HDL), Systolic Arrays, Deep Learning HW Accelerators, AXI Protocol, Vivado / Synopsys Design Compiler.

### Project 15: PCIe / AXI Bus Protocol Controller
- *Repository:* [AXI4-Lite Memory Controller](https://github.com/krhrishabh14/AXI4-Lite-Compliant-Custom-Memory-Controller-Interconnect-SystemVerilog-) (design only. Does not cover PCIe)
- *Goal:* Write an AXI4-Lite and PCIe bus controller for transfers between a host and custom hardware.
- *Key Features:* Master/Slave state machines, burst transaction handling, split transactions, DMA engine integration, SystemVerilog assertions (SVA).
- *Skills needed:* PCIe Architecture, AXI4 Protocol, Bus Interconnects, SystemVerilog Assertions, Functional Verification, Hardware Interfaces.

### Project 16: GPU Functional Simulator
- *Repository:* [GPU Functional Simulator](https://github.com/krhrishabh14/GPU-Functional-Simulator) (working, with estimated timing)
- *Goal:* Write a GPU simulator that runs SIMT instructions and reports cache hit rates and warp scheduling.
- *Key Features:* Warp scheduler simulation, scoreboarding mechanism, SIMT branching/divergence stacks, cache/memory hierarchy modeling.
- *Skills needed:* C++, Computer Architecture, SIMT Execution Model, GPGPU Microarchitecture, Performance Modeling & Metrics.

---

## Category 5: High-Performance Graphics, Digital Twins & Systems

### Project 17: Physically-Based Rendering (PBR) Engine with OpenUSD
- *Repository:* [OpenUSD PBR Renderer](https://github.com/krhrishabh14/OpenUSD-PBR-Renderer) (design only)
- *Goal:* Write a physically based renderer with OpenUSD and Vulkan ray tracing.
- *Key Features:* OpenUSD scene parsing and stage composition, Cook-Torrance BRDF shading models, image-based lighting (IBL), real-time ray-traced shadows and GI.
- *Skills needed:* OpenUSD API, C++, Vulkan / DirectX 12 / OptiX, Physically Based Rendering (PBR), Shading Languages (GLSL/HLSL/SLANG).

### Project 18: Digital Twin Factory Floor Simulation
- *Repository:* [Digital Twin Factory Simulation](https://github.com/krhrishabh14/Digital-Twin-Factory-Simulation) (design only)
- *Goal:* Build a factory digital twin in Omniverse that follows live IoT sensor data.
- *Key Features:* Real-time bi-directional IoT data streaming (MQTT/WebSockets), rigid body physics simulation, Omniverse Nucleus collaboration, USD scene composition.
- *Skills needed:* NVIDIA Omniverse, USD (Universal Scene Description), PhysX Engine, IoT Data Pipelines (MQTT), Python, C++.

### Project 19: High-Speed Network Packet Processor (DPDK / RDMA)
- *Repository:* [High-Speed Packet Processor](https://github.com/krhrishabh14/High-Speed-Packet-Processor) (design only)
- *Goal:* Build a kernel-bypass packet pipeline with DPDK and RDMA.
- *Key Features:* Kernel-bypass packet capture, ring buffer queues, RoCE v2 implementation, zero-copy packet transfer into GPU memory (GPUDirect RDMA).
- *Skills needed:* C++, DPDK (Data Plane Development Kit), RDMA / InfiniBand, Linux Networking, Kernel-Bypass Protocols, PCIe Bandwidth Tuning.

### Project 20: Linux Kernel Driver for a PCIe Virtual Device
- *Repository:* [Linux Character Device Driver](https://github.com/krhrishabh14/Custom-Linux-Kernel-Module-PCIe-Char-Device-Driver) (working, tested in QEMU)
- *Goal:* Write a Linux character driver for a simulated PCIe accelerator, with `ioctl` and DMA.
- *Key Features:* Character device registration, DMA buffer allocation (`dma_alloc_coherent`), interrupt handling (MSI-X), memory mapping (`mmap`), `sysfs`/`procfs` interfaces.
- *Skills needed:* Linux Kernel Programming, C, PCIe Device Drivers, Memory Management (DMA, Page Tables), Concurrency & Synchronization (Spinlocks, Mutexes).

---

## Skills Summary & Tech Stack Matrix

| Skill Category | Technologies & Tools Used |
| :--- | :--- |
| GPU Programming & Compute | CUDA C/C++, CUTLASS, TensorRT, OptiX, OpenCL, Thrust, cuBLAS, cuDNN, cuDF, FlashAttention |
| NVIDIA Platforms & SDKs | NVIDIA NIM, DeepStream, Isaac ROS, Isaac Sim, Omniverse (OpenUSD), NeMo, Megatron-LM |
| Languages & Frameworks | C++, C, Python, SystemVerilog, Verilog, PyTorch, LibTorch, ROS 2, OpenUSD |
| Hardware & Architecture | RISC-V ISA, ASIC/FPGA Synthesis, AXI4, PCIe Gen4/5, Systolic Arrays, NVDLA Architecture, SIMT Scheduling |
| Systems & Networking | Linux Kernel Driver Development, DPDK, RDMA / RoCE, GPUDirect, POSIX Threads, DMA, Memory Allocators |
| Tools & Profiling | Nsight Systems, Nsight Compute, ModelSim, Vivado, Docker, Git, CMake, GDB |

---


## Author

**Hrishabh Kumar** · [GitHub](https://github.com/krhrishabh14) · [LinkedIn](https://www.linkedin.com/in/hrishabh-kumar-01b941282)
