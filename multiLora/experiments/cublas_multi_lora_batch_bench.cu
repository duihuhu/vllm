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

static void run_one(cublasHandle_t handle, int hidden, int rank, int adapters,
                    int requests_per_adapter, int warmup, int iterations) {
  std::vector<half*> xs(adapters, nullptr);
  std::vector<half*> as(adapters, nullptr);
  std::vector<half*> bs(adapters, nullptr);
  std::vector<half*> tmps(adapters, nullptr);
  std::vector<half*> outs(adapters, nullptr);

  const size_t x_elems = static_cast<size_t>(requests_per_adapter) * hidden;
  const size_t a_elems = static_cast<size_t>(hidden) * rank;
  const size_t b_elems = static_cast<size_t>(rank) * hidden;
  const size_t tmp_elems = static_cast<size_t>(requests_per_adapter) * rank;
  const size_t out_elems = static_cast<size_t>(requests_per_adapter) * hidden;

  for (int i = 0; i < adapters; ++i) {
    check_cuda(cudaMalloc(&xs[i], sizeof(half) * x_elems), "malloc x");
    check_cuda(cudaMalloc(&as[i], sizeof(half) * a_elems), "malloc a");
    check_cuda(cudaMalloc(&bs[i], sizeof(half) * b_elems), "malloc b");
    check_cuda(cudaMalloc(&tmps[i], sizeof(half) * tmp_elems), "malloc tmp");
    check_cuda(cudaMalloc(&outs[i], sizeof(half) * out_elems), "malloc out");
    check_cuda(cudaMemset(xs[i], 1, sizeof(half) * x_elems), "memset x");
    check_cuda(cudaMemset(as[i], 1, sizeof(half) * a_elems), "memset a");
    check_cuda(cudaMemset(bs[i], 1, sizeof(half) * b_elems), "memset b");
  }

  const half alpha = __float2half(1.0f);
  const half beta = __float2half(0.0f);

  auto run_all = [&]() {
    for (int i = 0; i < adapters; ++i) {
      check_cublas(
          cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, rank,
                       requests_per_adapter, hidden, &alpha, as[i], CUDA_R_16F,
                       rank, xs[i], CUDA_R_16F, hidden, &beta, tmps[i],
                       CUDA_R_16F, rank, CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT_TENSOR_OP),
          "gemm xA");
      check_cublas(
          cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, hidden,
                       requests_per_adapter, rank, &alpha, bs[i], CUDA_R_16F,
                       hidden, tmps[i], CUDA_R_16F, rank, &beta, outs[i],
                       CUDA_R_16F, hidden, CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT_TENSOR_OP),
          "gemm tmpB");
    }
  };

  for (int i = 0; i < warmup; ++i) {
    run_all();
  }
  check_cuda(cudaDeviceSynchronize(), "warmup sync");

  cudaEvent_t start, stop;
  check_cuda(cudaEventCreate(&start), "event start");
  check_cuda(cudaEventCreate(&stop), "event stop");
  std::vector<float> ms;
  ms.reserve(iterations);
  for (int i = 0; i < iterations; ++i) {
    check_cuda(cudaEventRecord(start), "record start");
    run_all();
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
  const float mean_ms = sum / ms.size();
  const int total_requests = adapters * requests_per_adapter;
  const double flops_per_request =
      4.0 * static_cast<double>(hidden) * static_cast<double>(rank);
  const double total_flops = flops_per_request * total_requests;
  const double tflops = total_flops / (static_cast<double>(mean_ms) * 1.0e9);

  std::printf(
      "{\"benchmark\":\"cublas_multi_lora_batch\",\"device\":\"cuda\","
      "\"dtype\":\"fp16\",\"hidden_size\":%d,\"rank\":%d,"
      "\"adapters\":%d,\"requests_per_adapter\":%d,"
      "\"total_requests\":%d,\"mean_ms\":%.6f,\"p50_ms\":%.6f,"
      "\"p95_ms\":%.6f,\"per_request_us\":%.6f,"
      "\"requests_per_ms\":%.6f,\"effective_tflops\":%.6f,"
      "\"iterations\":%d}\n",
      hidden, rank, adapters, requests_per_adapter, total_requests, mean_ms,
      percentile(ms, 50.0f), percentile(ms, 95.0f),
      mean_ms * 1000.0 / total_requests, total_requests / mean_ms, tflops,
      iterations);

  check_cuda(cudaEventDestroy(start), "destroy start");
  check_cuda(cudaEventDestroy(stop), "destroy stop");
  for (int i = 0; i < adapters; ++i) {
    cudaFree(xs[i]);
    cudaFree(as[i]);
    cudaFree(bs[i]);
    cudaFree(tmps[i]);
    cudaFree(outs[i]);
  }
}

int main(int argc, char** argv) {
  std::vector<int> hidden_sizes = {1024, 4096};
  std::vector<int> ranks = {8, 16, 32, 64};
  std::vector<int> adapters = {1, 4, 8, 16};
  std::vector<int> requests_per_adapter = {1, 2, 4, 8};
  int warmup = 20;
  int iterations = 100;

  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--hidden-sizes") && i + 1 < argc) {
      hidden_sizes = parse_list(argv[++i]);
    } else if (!std::strcmp(argv[i], "--ranks") && i + 1 < argc) {
      ranks = parse_list(argv[++i]);
    } else if (!std::strcmp(argv[i], "--adapters") && i + 1 < argc) {
      adapters = parse_list(argv[++i]);
    } else if (!std::strcmp(argv[i], "--requests-per-adapter") &&
               i + 1 < argc) {
      requests_per_adapter = parse_list(argv[++i]);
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
      for (int adapter_count : adapters) {
        for (int reqs : requests_per_adapter) {
          run_one(handle, hidden, rank, adapter_count, reqs, warmup, iterations);
        }
      }
    }
  }
  check_cublas(cublasDestroy(handle), "cublas destroy");
  return 0;
}
