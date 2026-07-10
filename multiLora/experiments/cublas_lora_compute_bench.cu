#include <cublas_v2.h>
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

static void run_one(cublasHandle_t handle, int hidden, int rank, int batch,
                    int warmup, int iterations) {
  half *x = nullptr, *a = nullptr, *b = nullptr, *tmp = nullptr, *out = nullptr;
  check_cuda(cudaMalloc(&x, sizeof(half) * batch * hidden), "malloc x");
  check_cuda(cudaMalloc(&a, sizeof(half) * hidden * rank), "malloc a");
  check_cuda(cudaMalloc(&b, sizeof(half) * rank * hidden), "malloc b");
  check_cuda(cudaMalloc(&tmp, sizeof(half) * batch * rank), "malloc tmp");
  check_cuda(cudaMalloc(&out, sizeof(half) * batch * hidden), "malloc out");
  check_cuda(cudaMemset(x, 1, sizeof(half) * batch * hidden), "memset x");
  check_cuda(cudaMemset(a, 1, sizeof(half) * hidden * rank), "memset a");
  check_cuda(cudaMemset(b, 1, sizeof(half) * rank * hidden), "memset b");

  const half alpha = __float2half(1.0f);
  const half beta = __float2half(0.0f);

  auto run_gemms = [&]() {
    check_cublas(
        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, rank, batch, hidden,
                     &alpha, a, CUDA_R_16F, rank, x, CUDA_R_16F, hidden, &beta,
                     tmp, CUDA_R_16F, rank, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        "gemm xA");
    check_cublas(
        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, hidden, batch, rank,
                     &alpha, b, CUDA_R_16F, hidden, tmp, CUDA_R_16F, rank,
                     &beta, out, CUDA_R_16F, hidden, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        "gemm tmpB");
  };

  for (int i = 0; i < warmup; ++i) {
    run_gemms();
  }
  check_cuda(cudaDeviceSynchronize(), "warmup sync");

  cudaEvent_t start, stop;
  check_cuda(cudaEventCreate(&start), "event start");
  check_cuda(cudaEventCreate(&stop), "event stop");
  std::vector<float> ms;
  ms.reserve(iterations);
  for (int i = 0; i < iterations; ++i) {
    check_cuda(cudaEventRecord(start), "record start");
    run_gemms();
    check_cuda(cudaEventRecord(stop), "record stop");
    check_cuda(cudaEventSynchronize(stop), "sync stop");
    float elapsed = 0.0f;
    check_cuda(cudaEventElapsedTime(&elapsed, start, stop), "elapsed");
    ms.push_back(elapsed);
  }

  float sum = 0.0f;
  for (float x_ms : ms) {
    sum += x_ms;
  }
  std::printf(
      "{\"benchmark\":\"cublas_lora_compute\",\"device\":\"cuda\","
      "\"dtype\":\"fp16\",\"hidden_size\":%d,\"rank\":%d,\"batch\":%d,"
      "\"mean_ms\":%.6f,\"p50_ms\":%.6f,\"p95_ms\":%.6f,"
      "\"iterations\":%d}\n",
      hidden, rank, batch, sum / ms.size(), percentile(ms, 50.0f),
      percentile(ms, 95.0f), iterations);

  check_cuda(cudaEventDestroy(start), "destroy start");
  check_cuda(cudaEventDestroy(stop), "destroy stop");
  cudaFree(x);
  cudaFree(a);
  cudaFree(b);
  cudaFree(tmp);
  cudaFree(out);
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

int main(int argc, char** argv) {
  std::vector<int> hidden_sizes = {1024, 2048, 4096};
  std::vector<int> ranks = {8, 16, 32};
  std::vector<int> batches = {1, 8, 32};
  int warmup = 20;
  int iterations = 100;

  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--hidden-sizes") && i + 1 < argc) {
      hidden_sizes = parse_list(argv[++i]);
    } else if (!std::strcmp(argv[i], "--ranks") && i + 1 < argc) {
      ranks = parse_list(argv[++i]);
    } else if (!std::strcmp(argv[i], "--batches") && i + 1 < argc) {
      batches = parse_list(argv[++i]);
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
        run_one(handle, hidden, rank, batch, warmup, iterations);
      }
    }
  }
  check_cublas(cublasDestroy(handle), "cublas destroy");
  return 0;
}
