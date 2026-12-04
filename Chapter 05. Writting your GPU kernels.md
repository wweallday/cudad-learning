---
id: Chapter 05. Writting your GPU kernels
aliases: []
tags: []
---

[[cuda-course/05_Writing_your_First_Kernels/01 CUDA Basics/README.md]]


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
## Threads
* each thread has its own memory (registers) and private to the thread
## Warps

* CUDA borrows the word "warp" for a group of threads that run together (32 threads on NVIDIA GPUs).
* Each warp lives inside a block and runs its threads in lockstep.
* Instructions are issued to the warp, which then tells all 32 threads what to do. Threads don't fetch instructions individually.
* Keep this in mind: when threads in a warp take different branches, the warp runs each branch one after another. Threads not on the current branch sit idle (masked off) during that step. 
```
if (a == x)
    do k      // threads where a == x do this; the rest wait
else
    do l      // threads where a != x do this; the rest wait
```
    * but dont need to care too much it already been taken care of until some shit is slow and you need to dive deep

# [[cuda-course/05_Writing_your_First_Kernels/01 CUDA Basics/Basics of Basics|BASIC THUGANOMICS]]

## CUDA Thread index
In CUDA, Each thread has a unique identifier that can be used to determine its position within the grid and block. The following variables are commonly used for this purpose:

1. **`threadIdx`**:  
   - A 3-component vector (`threadIdx.x`, `threadIdx.y`, `threadIdx.z`) that gives the thread's position within its block.
   - Example: If you have a 1D block of 256 threads, `threadIdx.x` ranges from `0` to `255`.

2. **`blockDim`**:  
   - A 3-component vector (`blockDim.x`, `blockDim.y`, `blockDim.z`) that specifies the dimensions of the block.
   - Example: If your block is 256 threads in the x-direction, `blockDim.x` is `256`.

3. **`blockIdx`**:  
   - A 3-component vector (`blockIdx.x`, `blockIdx.y`, `blockIdx.z`) that gives the block's position within the grid.
   - Example: If you have a 1D grid of 10 blocks, `blockIdx.x` ranges from `0` to `9`.

4. **`gridDim`**:  
   - A 3-component vector (`gridDim.x`, `gridDim.y`, `gridDim.z`) that specifies the dimensions of the grid.
   - Example: If your grid has 10 blocks in the x-direction, `gridDim.x` is `10`.

## Kernel Launch Parameters

* `dim3` a 3D vector
```cpp
dim3 gridDim(4, 4, 1); // 4 blocks in x, 4 block in y, 1 block in z
```

* other int type specify 1D vector
```cpp
int gridDim = 16; // 16 blocks
int blockDim = 32; // 32 threads per block
<<<gridDim, blockDim>>>
// these aren't dim3 types but they are still valid if the indexing scheme is 1D
```

- The execution configuration (of a global function call) is specified by inserting an expression of the form `<<<gridDim, blockDim, Ns, S>>>`, where:

  - Dg (dim3) specifies the dimension and size of the grid.
  - Db (dim3) specifies the dimension and size of each block
  - Ns (size_t) specifies the number of bytes in shared memory that is dynamically allocated per block for this call in addition to the statically allocated memory. (typically omitted)
  - S (cudaStream_t) specifies the associated stream, is an optional parameter which defaults to 0.

    * Right now just care about the Dg and Db

## Thread Sync
- `cudaDeviceSynchronize();` ⇒ wait until the next line of code to run. Called from your `int main() {}` or another non`__global__` function.
* `__syncthreads()`
* `__syncwarp()`
--> same idea but smaller scale called inside the kernel

## Thread Safety
- when a piece of code is “thread-safe” it can be run by multiple threads at the same time
  without leading to race conditions or other unexpected behaviour.

- race conditions are where one thread starts the next task before another finishes.
  * Example: many threads run counter = counter + 1 on the same variable. Some increments overwrite each other, so the final value is too small.
* Fix for shared updates: use an atomic operation such as atomicAdd(&counter, 1). It makes each read-modify-write happen as one indivisible step, like a queue for that one memory location.
* Fix for ordering: use __syncthreads() inside a kernel so every thread in the block waits at the same point before continuing, like a pass-by checkpoint.
* Only synchronizes within a block: threads in different blocks can't be synchronized inside a kernel.
* cudaDeviceSynchronize() is not a thread fix: it's a CPU wait for the GPU to finish, called from main. It orders the CPU and GPU, not the threads.
```cuda
// contents of 01_vector_add_v1.cu
```
* Structure: CPU use `for` loop vs GPU kernel one thread per element
* Index:```int i = blockIdx.x * blockDim.x + threadIdx.x;``` loop counter (`i++`), `if (i<n)` guard the loops (end condition)
* if want to do cpu vs gpu benchmark run some 'warmup' so the cuda run time can initializes (GPU clock ramp up, copy, etc) so gpu doesnt affect the cost
* sizeof() is a operator
* reductions (e.g summing d_c) need threads to combine result: shared memory plus `__synchtreads()` in a tree pattern, or multieple passes.
