#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check_cuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
    std::exit(1);
  }
}

static void check_cublas(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr, "%s: cublas status %d\n", what, static_cast<int>(status));
    std::exit(1);
  }
}

static float percentile(std::vector<float> values, float q) {
  std::sort(values.begin(), values.end());
  if (values.empty()) {
    return 0.0f;
  }
  const float pos = (q / 100.0f) * (values.size() - 1);
  const size_t lo = static_cast<size_t>(pos);
  const size_t hi = std::min(lo + 1, values.size() - 1);
  const float frac = pos - lo;
  return values[lo] * (1.0f - frac) + values[hi] * frac;
}

__global__ void decode_int8_to_half(const int8_t* __restrict__ x,
                                    half* __restrict__ out, int elems,
                                    float scale) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < elems) {
    out[idx] = __float2half(static_cast<float>(x[idx]) * scale);
  }
}

__global__ void decode_int4_to_half(const uint8_t* __restrict__ packed,
                                    half* __restrict__ out, int elems,
                                    float scale) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < elems) {
    const uint8_t byte = packed[idx >> 1];
    int value = (idx & 1) ? ((byte >> 4) & 0x0f) : (byte & 0x0f);
    if (value >= 8) {
      value -= 16;
    }
    out[idx] = __float2half(static_cast<float>(value) * scale);
  }
}

__global__ void fused_int8_xa(const int8_t* __restrict__ x,
                              const half* __restrict__ a,
                              float* __restrict__ tmp, int rows, int hidden,
                              int rank, float scale) {
  extern __shared__ float smem[];
  const int row = blockIdx.x;
  const int r = blockIdx.y;
  float sum = 0.0f;
  for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
    const float xv = static_cast<float>(x[row * hidden + h]) * scale;
    const float av = __half2float(a[h * rank + r]);
    sum += xv * av;
  }
  smem[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      smem[threadIdx.x] += smem[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    tmp[row * rank + r] = smem[0];
  }
}

__global__ void fused_int8_xa_half_tmp(const int8_t* __restrict__ x,
                                       const half* __restrict__ a,
                                       half* __restrict__ tmp, int rows,
                                       int hidden, int rank, float scale) {
  extern __shared__ float smem[];
  const int row = blockIdx.x;
  const int r = blockIdx.y;
  float sum = 0.0f;
  for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
    const float xv = static_cast<float>(x[row * hidden + h]) * scale;
    const float av = __half2float(a[h * rank + r]);
    sum += xv * av;
  }
  smem[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      smem[threadIdx.x] += smem[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    tmp[row * rank + r] = __float2half(smem[0]);
  }
}

__global__ void fused_int4_xa(const uint8_t* __restrict__ packed,
                              const half* __restrict__ a,
                              float* __restrict__ tmp, int rows, int hidden,
                              int rank, float scale) {
  extern __shared__ float smem[];
  const int row = blockIdx.x;
  const int r = blockIdx.y;
  float sum = 0.0f;
  const int row_offset = row * hidden;
  for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
    const int idx = row_offset + h;
    const uint8_t byte = packed[idx >> 1];
    int value = (idx & 1) ? ((byte >> 4) & 0x0f) : (byte & 0x0f);
    if (value >= 8) {
      value -= 16;
    }
    const float xv = static_cast<float>(value) * scale;
    const float av = __half2float(a[h * rank + r]);
    sum += xv * av;
  }
  smem[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      smem[threadIdx.x] += smem[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    tmp[row * rank + r] = smem[0];
  }
}

__global__ void fused_int4_xa_half_tmp(const uint8_t* __restrict__ packed,
                                       const half* __restrict__ a,
                                       half* __restrict__ tmp, int rows,
                                       int hidden, int rank, float scale) {
  extern __shared__ float smem[];
  const int row = blockIdx.x;
  const int r = blockIdx.y;
  float sum = 0.0f;
  const int row_offset = row * hidden;
  for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
    const int idx = row_offset + h;
    const uint8_t byte = packed[idx >> 1];
    int value = (idx & 1) ? ((byte >> 4) & 0x0f) : (byte & 0x0f);
    if (value >= 8) {
      value -= 16;
    }
    const float xv = static_cast<float>(value) * scale;
    const float av = __half2float(a[h * rank + r]);
    sum += xv * av;
  }
  smem[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      smem[threadIdx.x] += smem[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    tmp[row * rank + r] = __float2half(smem[0]);
  }
}

__global__ void project_b(const float* __restrict__ tmp,
                          const half* __restrict__ b,
                          half* __restrict__ out, int rows, int hidden,
                          int rank) {
  extern __shared__ float smem[];
  const int row = blockIdx.x;
  const int h = blockIdx.y;
  float sum = 0.0f;
  for (int r = threadIdx.x; r < rank; r += blockDim.x) {
    const float tv = tmp[row * rank + r];
    const float bv = __half2float(b[r * hidden + h]);
    sum += tv * bv;
  }
  smem[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      smem[threadIdx.x] += smem[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    out[row * hidden + h] = __float2half(smem[0]);
  }
}

template <typename Fn>
static std::vector<float> time_kernel(Fn&& fn, int warmup, int iterations) {
  for (int i = 0; i < warmup; ++i) {
    fn();
  }
  check_cuda(cudaDeviceSynchronize(), "warmup sync");

  cudaEvent_t start, stop;
  check_cuda(cudaEventCreate(&start), "event start");
  check_cuda(cudaEventCreate(&stop), "event stop");
  std::vector<float> ms;
  ms.reserve(iterations);
  for (int i = 0; i < iterations; ++i) {
    check_cuda(cudaEventRecord(start), "record start");
    fn();
    check_cuda(cudaEventRecord(stop), "record stop");
    check_cuda(cudaEventSynchronize(stop), "sync stop");
    float elapsed = 0.0f;
    check_cuda(cudaEventElapsedTime(&elapsed, start, stop), "elapsed");
    ms.push_back(elapsed);
  }
  check_cuda(cudaEventDestroy(start), "destroy start");
  check_cuda(cudaEventDestroy(stop), "destroy stop");
  return ms;
}

static void print_row(const char* op, const char* dtype, int hidden, int rank,
                      int batch, int block_size, const std::vector<float>& ms) {
  float sum = 0.0f;
  for (float x : ms) {
    sum += x;
  }
  std::printf(
      "{\"benchmark\":\"cuda_lowbit_lora_fused\",\"op\":\"%s\","
      "\"dtype\":\"%s\",\"hidden_size\":%d,\"rank\":%d,\"batch\":%d,"
      "\"block_size\":%d,\"rows\":%d,\"mean_ms\":%.6f,"
      "\"p50_ms\":%.6f,\"p95_ms\":%.6f,\"iterations\":%zu}\n",
      op, dtype, hidden, rank, batch, block_size, batch * block_size,
      sum / ms.size(), percentile(ms, 50.0f), percentile(ms, 95.0f),
      ms.size());
}

static std::vector<int> parse_list(const char* value) {
  std::vector<int> out;
  const char* start = value;
  while (*start) {
    char* end = nullptr;
    long v = std::strtol(start, &end, 10);
    if (end != start) {
      out.push_back(static_cast<int>(v));
    }
    start = (*end == ',') ? end + 1 : end;
    if (!*start) {
      break;
    }
  }
  return out;
}

static void run_one(int hidden, int rank, int batch, int block_size, int warmup,
                    int iterations, cublasHandle_t handle) {
  const int rows = batch * block_size;
  const int elems = rows * hidden;
  int8_t* x8 = nullptr;
  uint8_t* x4 = nullptr;
  half* decoded = nullptr;
  half* a = nullptr;
  half* b = nullptr;
  half* out = nullptr;
  float* tmp = nullptr;
  half* tmp_half = nullptr;
  check_cuda(cudaMalloc(&x8, elems), "malloc x8");
  check_cuda(cudaMalloc(&x4, (elems + 1) / 2), "malloc x4");
  check_cuda(cudaMalloc(&decoded, sizeof(half) * elems), "malloc decoded");
  check_cuda(cudaMalloc(&a, sizeof(half) * hidden * rank), "malloc a");
  check_cuda(cudaMalloc(&b, sizeof(half) * rank * hidden), "malloc b");
  check_cuda(cudaMalloc(&out, sizeof(half) * elems), "malloc out");
  check_cuda(cudaMalloc(&tmp, sizeof(float) * rows * rank), "malloc tmp");
  check_cuda(cudaMalloc(&tmp_half, sizeof(half) * rows * rank), "malloc tmp half");
  check_cuda(cudaMemset(x8, 1, elems), "memset x8");
  check_cuda(cudaMemset(x4, 0x11, (elems + 1) / 2), "memset x4");
  check_cuda(cudaMemset(a, 1, sizeof(half) * hidden * rank), "memset a");
  check_cuda(cudaMemset(b, 1, sizeof(half) * rank * hidden), "memset b");

  const int threads = 256;
  const int blocks = (elems + threads - 1) / threads;
  const float scale = 0.01f;
  auto int8_decode = [&]() {
    decode_int8_to_half<<<blocks, threads>>>(x8, decoded, elems, scale);
  };
  auto int4_decode = [&]() {
    decode_int4_to_half<<<blocks, threads>>>(x4, decoded, elems, scale);
  };
  dim3 fused_grid(rows, rank);
  const size_t shmem = sizeof(float) * threads;
  auto int8_fused = [&]() {
    fused_int8_xa<<<fused_grid, threads, shmem>>>(x8, a, tmp, rows, hidden,
                                                  rank, scale);
  };
  auto int4_fused = [&]() {
    fused_int4_xa<<<fused_grid, threads, shmem>>>(x4, a, tmp, rows, hidden,
                                                  rank, scale);
  };
  dim3 b_grid(rows, hidden);
  auto int8_full = [&]() {
    fused_int8_xa<<<fused_grid, threads, shmem>>>(x8, a, tmp, rows, hidden,
                                                  rank, scale);
    project_b<<<b_grid, threads, shmem>>>(tmp, b, out, rows, hidden, rank);
  };
  auto int4_full = [&]() {
    fused_int4_xa<<<fused_grid, threads, shmem>>>(x4, a, tmp, rows, hidden,
                                                  rank, scale);
    project_b<<<b_grid, threads, shmem>>>(tmp, b, out, rows, hidden, rank);
  };
  const float alpha = 1.0f;
  const float beta = 0.0f;
  auto cublas_b = [&]() {
    check_cublas(
        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, hidden, rows, rank,
                     &alpha, b, CUDA_R_16F, hidden, tmp_half, CUDA_R_16F, rank,
                     &beta, out, CUDA_R_16F, hidden, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        "cublas B projection");
  };
  auto int8_full_cublas = [&]() {
    fused_int8_xa_half_tmp<<<fused_grid, threads, shmem>>>(x8, a, tmp_half,
                                                           rows, hidden, rank,
                                                           scale);
    cublas_b();
  };
  auto int4_full_cublas = [&]() {
    fused_int4_xa_half_tmp<<<fused_grid, threads, shmem>>>(x4, a, tmp_half,
                                                           rows, hidden, rank,
                                                           scale);
    cublas_b();
  };

  auto ms_i8_decode = time_kernel(int8_decode, warmup, iterations);
  print_row("decode_only", "int8", hidden, rank, batch, block_size,
            ms_i8_decode);
  auto ms_i4_decode = time_kernel(int4_decode, warmup, iterations);
  print_row("decode_only", "int4", hidden, rank, batch, block_size,
            ms_i4_decode);
  auto ms_i8_fused = time_kernel(int8_fused, warmup, iterations);
  print_row("fused_xa", "int8", hidden, rank, batch, block_size, ms_i8_fused);
  auto ms_i4_fused = time_kernel(int4_fused, warmup, iterations);
  print_row("fused_xa", "int4", hidden, rank, batch, block_size, ms_i4_fused);
  auto ms_i8_full = time_kernel(int8_full, warmup, iterations);
  print_row("fused_xa_plus_b", "int8", hidden, rank, batch, block_size,
            ms_i8_full);
  auto ms_i4_full = time_kernel(int4_full, warmup, iterations);
  print_row("fused_xa_plus_b", "int4", hidden, rank, batch, block_size,
            ms_i4_full);
  auto ms_i8_full_cublas = time_kernel(int8_full_cublas, warmup, iterations);
  print_row("fused_xa_plus_cublas_b", "int8", hidden, rank, batch, block_size,
            ms_i8_full_cublas);
  auto ms_i4_full_cublas = time_kernel(int4_full_cublas, warmup, iterations);
  print_row("fused_xa_plus_cublas_b", "int4", hidden, rank, batch, block_size,
            ms_i4_full_cublas);

  cudaFree(x8);
  cudaFree(x4);
  cudaFree(decoded);
  cudaFree(a);
  cudaFree(b);
  cudaFree(out);
  cudaFree(tmp);
  cudaFree(tmp_half);
}

int main(int argc, char** argv) {
  std::vector<int> hidden_sizes = {1024};
  std::vector<int> ranks = {8};
  std::vector<int> batches = {1, 4, 8};
  int block_size = 28;
  int warmup = 20;
  int iterations = 100;

  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--hidden-sizes") && i + 1 < argc) {
      hidden_sizes = parse_list(argv[++i]);
    } else if (!std::strcmp(argv[i], "--ranks") && i + 1 < argc) {
      ranks = parse_list(argv[++i]);
    } else if (!std::strcmp(argv[i], "--batches") && i + 1 < argc) {
      batches = parse_list(argv[++i]);
    } else if (!std::strcmp(argv[i], "--block-size") && i + 1 < argc) {
      block_size = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--warmup") && i + 1 < argc) {
      warmup = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--iterations") && i + 1 < argc) {
      iterations = std::atoi(argv[++i]);
    }
  }

  cublasHandle_t handle;
  check_cublas(cublasCreate(&handle), "cublas create");
  for (int hidden : hidden_sizes) {
    for (int rank : ranks) {
      for (int batch : batches) {
        run_one(hidden, rank, batch, block_size, warmup, iterations, handle);
      }
    }
  }
  check_cublas(cublasDestroy(handle), "cublas destroy");
  return 0;
}
