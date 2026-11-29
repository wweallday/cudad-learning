---
id: Chapter 05. Writting your GPU kernels
aliases: []
tags: []
---


## Path of the Program

`code -> CPU -> GPU -> GPU compute -> CPU -> output`

## Naming Scheme

* `h_A` refers to host (CPU) for variable name "A"
* `d_A` refers to device (GPU) for variable name "A"
* `__host__`: Runs on the CPU, called from the CPU.
* `__device__`: Runs on the GPU, called from other GPU code (`__device__` or `__global__`).
* `__global__`: Runs on the GPU, called from the CPU (via `<<<...>>>`).

If CPU code wants to run a `__device__` function, it launches a `__global__` kernel on the GPU, and that kernel calls the `__device__` function. Marking a function with both avoids needing a wrapper kernel when compiling for both sides:

* **Dynamic Parallelism (modern GPUs):** A `__global__` kernel can also launch another `__global__` kernel on the GPU when Dynamic Parallelism is enabled, though CPU-to-`__global__` is still the standard entry point.
* **`__host__ __device__` together:** If you mark a function with both, it compiles for both CPU and GPU so either side can call it directly without going through a kernel wrapper.

## Memory Management

* `cudaMalloc` allocates memory on VRAM (also called global memory).
* `cudaMemcpy` copies data between device and host, host and device, or device and device.
* `cudaFree` frees memory on the device.

## NVCC

* Host code
  * modified to run kernels 
  * compiled to x86 binary
* Devicde code
  * compiled to PTX (parallel thread) 
  * stable across multiple GPU
* JIT (just in time)
  * PTX to native GPU instructions
  * allows for forward compatiblity

## CUDA hierarchy?
1. Kernel executes in a thread (kernel is the code/function)
  * GPU give the threads to do a tasks ( CPU gives tasks to thread)
2. Group of Threads == THread Blocks (Blocks)
3. Blocks grouped into a Grid
  * Threads are workers
  * Block are like a floor that have the workers
  * Grid is the building
  * Blocks in a grid can't directly sync or share memory with each other, so keep them independent.
4. Kernel executed as a Grid of Blocks of Threads
  * The whole building is doing one job (kernel) but every worker has different data but the same code/function
### 4 technical terms:
- `gridDim` ⇒ number of blocks in the grid
- `blockIdx` ⇒ index of the block in the grid
- `blockDim` ⇒ number of threads in a block
- `threadIdx` ⇒ index of the thread in the block



