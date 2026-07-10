#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static void check_cuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
    std::exit(1);
  }
}

static void check_cublas(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr, "%s: cublas status %d\n", what,
                 static_cast<int>(status));
    std::exit(1);
  }
}

__global__ void fill_int8(int8_t* out, int elems) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < elems) {
    out[idx] = static_cast<int8_t>((idx % 13) - 6);
  }
}

__global__ void fused_int8_xa_half_tmp(const int8_t* __restrict__ x,
                                       const half* __restrict__ a,
                                       half* __restrict__ tmp, int rows,
                                       int in_features, int rank,
                                       float scale) {
  extern __shared__ float smem[];
  const int row = blockIdx.x;
  const int r = blockIdx.y;
  float sum = 0.0f;
  for (int h = threadIdx.x; h < in_features; h += blockDim.x) {
    const float xv = static_cast<float>(x[row * in_features + h]) * scale;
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
    tmp[row * rank + r] = __float2half(sum + smem[0] - sum);
  }
}

static std::vector<char> read_file(const char* path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "failed to open %s\n", path);
    std::exit(1);
  }
  return std::vector<char>(std::istreambuf_iterator<char>(in),
                           std::istreambuf_iterator<char>());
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

int main(int argc, char** argv) {
  const char* module = "unknown";
  const char* a_path = nullptr;
  const char* b_path = nullptr;
  int in_features = 0;
  int out_features = 0;
  int rank = 0;
  int batch = 8;
  int rows = 8;
  int iterations = 100;
  int warmup = 20;
  float scaling = 1.0f;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--module") && i + 1 < argc) {
      module = argv[++i];
    } else if (!std::strcmp(argv[i], "--a") && i + 1 < argc) {
      a_path = argv[++i];
    } else if (!std::strcmp(argv[i], "--b") && i + 1 < argc) {
      b_path = argv[++i];
    } else if (!std::strcmp(argv[i], "--in") && i + 1 < argc) {
      in_features = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) {
      out_features = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--rank") && i + 1 < argc) {
      rank = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--batch") && i + 1 < argc) {
      batch = std::atoi(argv[++i]);
      rows = batch;
    } else if (!std::strcmp(argv[i], "--rows") && i + 1 < argc) {
      rows = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--iterations") && i + 1 < argc) {
      iterations = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--warmup") && i + 1 < argc) {
      warmup = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--scaling") && i + 1 < argc) {
      scaling = std::atof(argv[++i]);
    }
  }
  if (!a_path || !b_path || in_features <= 0 || out_features <= 0
      || rank <= 0 || rows <= 0) {
    std::fprintf(stderr,
                 "usage: --module M --a A.fp16 --b B.fp16 --in N --out M "
                 "--rank R [--rows rows] [--scaling s]\n");
    return 2;
  }

  const std::vector<char> a_host = read_file(a_path);
  const std::vector<char> b_host = read_file(b_path);
  const size_t a_expected = sizeof(half) * static_cast<size_t>(rank)
                            * static_cast<size_t>(in_features);
  const size_t b_expected = sizeof(half) * static_cast<size_t>(out_features)
                            * static_cast<size_t>(rank);
  if (a_host.size() != a_expected || b_host.size() != b_expected) {
    std::fprintf(stderr,
                 "weight size mismatch A=%zu expected=%zu B=%zu expected=%zu\n",
                 a_host.size(), a_expected, b_host.size(), b_expected);
    return 3;
  }

  int8_t* x = nullptr;
  half* a = nullptr;
  half* b = nullptr;
  half* tmp = nullptr;
  half* out = nullptr;
  check_cuda(cudaMalloc(&x, static_cast<size_t>(rows) * in_features),
             "malloc x");
  check_cuda(cudaMalloc(&a, a_expected), "malloc a");
  check_cuda(cudaMalloc(&b, b_expected), "malloc b");
  check_cuda(cudaMalloc(&tmp, sizeof(half) * static_cast<size_t>(rows) * rank),
             "malloc tmp");
  check_cuda(cudaMalloc(&out,
                        sizeof(half) * static_cast<size_t>(rows)
                            * out_features),
             "malloc out");
  const int threads = 256;
  fill_int8<<<(rows * in_features + threads - 1) / threads, threads>>>(
      x, rows * in_features);
  check_cuda(cudaMemcpy(a, a_host.data(), a_host.size(),
                        cudaMemcpyHostToDevice),
             "copy a");
  check_cuda(cudaMemcpy(b, b_host.data(), b_host.size(),
                        cudaMemcpyHostToDevice),
             "copy b");
  check_cuda(cudaDeviceSynchronize(), "setup sync");

  cublasHandle_t handle;
  check_cublas(cublasCreate(&handle), "cublas create");
  const float alpha = scaling;
  const float beta = 0.0f;
  const size_t shmem = sizeof(float) * threads;
  const float x_scale = 0.01f;

  std::vector<float> ms = time_kernel(
      [&]() {
        dim3 grid(rows, rank);
        fused_int8_xa_half_tmp<<<grid, threads, shmem>>>(
            x, a, tmp, rows, in_features, rank, x_scale);
        check_cublas(cublasGemmEx(
                         handle, CUBLAS_OP_N, CUBLAS_OP_N, out_features, rows,
                         rank, &alpha, b, CUDA_R_16F, out_features, tmp,
                         CUDA_R_16F, rank, &beta, out, CUDA_R_16F,
                         out_features, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                     "cublas B projection");
      },
      warmup, iterations);

  float sum = 0.0f;
  for (float x_ms : ms) {
    sum += x_ms;
  }
  std::printf(
      "{\"benchmark\":\"cuda_real_lora_module\",\"module\":\"%s\","
      "\"in_features\":%d,\"out_features\":%d,\"rank\":%d,\"rows\":%d,"
      "\"batch\":%d,\"dtype\":\"int8\",\"scaling\":%.6f,"
      "\"mean_ms\":%.6f,\"p50_ms\":%.6f,\"p95_ms\":%.6f,"
      "\"iterations\":%d}\n",
      module, in_features, out_features, rank, rows, batch, scaling,
      sum / ms.size(), percentile(ms, 50.0f), percentile(ms, 95.0f),
      iterations);

  check_cublas(cublasDestroy(handle), "cublas destroy");
  cudaFree(x);
  cudaFree(a);
  cudaFree(b);
  cudaFree(tmp);
  cudaFree(out);
  return 0;
}
