#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void check_cuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
    std::exit(1);
  }
}

float percentile(std::vector<float> values, float q) {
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

__global__ void fill_half(half* out, int elems) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < elems) {
    const float value = static_cast<float>((idx % 251) - 125) / 64.0f;
    out[idx] = __float2half(value);
  }
}

__global__ void fill_i8(int8_t* out, int elems) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < elems) {
    out[idx] = static_cast<int8_t>((idx % 127) - 63);
  }
}

__global__ void fill_i4(uint8_t* out, int packed_elems) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < packed_elems) {
    const int lo = (idx % 15) - 7;
    const int hi = ((idx + 5) % 15) - 7;
    out[idx] = static_cast<uint8_t>(lo & 0x0f)
        | static_cast<uint8_t>((hi & 0x0f) << 4);
  }
}

__global__ void encode_int8_from_half(const half* __restrict__ x,
                                      int8_t* __restrict__ out, int elems,
                                      float inv_scale) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < elems) {
    const float v = __half2float(x[idx]) * inv_scale;
    const int q = max(-127, min(127, static_cast<int>(nearbyintf(v))));
    out[idx] = static_cast<int8_t>(q);
  }
}

__global__ void encode_int4_from_half(const half* __restrict__ x,
                                      uint8_t* __restrict__ packed, int elems,
                                      float inv_scale) {
  const int pair = blockIdx.x * blockDim.x + threadIdx.x;
  const int idx0 = pair * 2;
  if (idx0 < elems) {
    const float v0 = __half2float(x[idx0]) * inv_scale;
    const int q0 = max(-7, min(7, static_cast<int>(nearbyintf(v0))));
    int q1 = 0;
    if (idx0 + 1 < elems) {
      const float v1 = __half2float(x[idx0 + 1]) * inv_scale;
      q1 = max(-7, min(7, static_cast<int>(nearbyintf(v1))));
    }
    packed[pair] = static_cast<uint8_t>(q0 & 0x0f)
        | static_cast<uint8_t>((q1 & 0x0f) << 4);
  }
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

template <typename Fn>
std::vector<float> time_cuda(Fn&& fn, int warmup, int iterations) {
  cudaStream_t stream;
  check_cuda(cudaStreamCreate(&stream), "create stream");
  for (int i = 0; i < warmup; ++i) {
    fn(stream);
  }
  check_cuda(cudaStreamSynchronize(stream), "warmup sync");

  cudaEvent_t start;
  cudaEvent_t stop;
  check_cuda(cudaEventCreate(&start), "create start");
  check_cuda(cudaEventCreate(&stop), "create stop");
  std::vector<float> ms;
  ms.reserve(iterations);
  for (int i = 0; i < iterations; ++i) {
    check_cuda(cudaEventRecord(start, stream), "record start");
    fn(stream);
    check_cuda(cudaEventRecord(stop, stream), "record stop");
    check_cuda(cudaEventSynchronize(stop), "sync stop");
    float elapsed = 0.0f;
    check_cuda(cudaEventElapsedTime(&elapsed, start, stop), "elapsed");
    ms.push_back(elapsed);
  }
  check_cuda(cudaEventDestroy(start), "destroy start");
  check_cuda(cudaEventDestroy(stop), "destroy stop");
  check_cuda(cudaStreamDestroy(stream), "destroy stream");
  return ms;
}

void print_row(const char* op, const char* dtype, const std::string& shape,
               int elems, size_t payload_bytes, const std::vector<float>& ms) {
  float sum = 0.0f;
  for (const float value : ms) {
    sum += value;
  }
  std::printf(
      "{\"benchmark\":\"cuda_provider_codec\",\"op\":\"%s\","
      "\"dtype\":\"%s\",\"shape\":\"%s\",\"elems\":%d,"
      "\"payload_bytes\":%zu,\"mean_ms\":%.6f,\"p50_ms\":%.6f,"
      "\"p95_ms\":%.6f,\"iterations\":%zu,\"scale_policy\":\"fixed\"}\n",
      op, dtype, shape.c_str(), elems, payload_bytes, sum / ms.size(),
      percentile(ms, 50.0f), percentile(ms, 95.0f), ms.size());
}

void run_case(const std::string& shape, int elems, int warmup,
              int iterations) {
  const int threads = 256;
  const int blocks = (elems + threads - 1) / threads;
  const int packed4 = (elems + 1) / 2;
  const float scale = 0.01f;
  const float inv_scale = 1.0f / scale;

  half* d_half = nullptr;
  int8_t* d_i8 = nullptr;
  uint8_t* d_i4 = nullptr;
  half* d_decoded = nullptr;
  void* h_fp16 = nullptr;
  void* h_i8 = nullptr;
  void* h_i4 = nullptr;

  check_cuda(cudaMalloc(&d_half, sizeof(half) * elems), "malloc d_half");
  check_cuda(cudaMalloc(&d_i8, elems), "malloc d_i8");
  check_cuda(cudaMalloc(&d_i4, packed4), "malloc d_i4");
  check_cuda(cudaMalloc(&d_decoded, sizeof(half) * elems),
             "malloc d_decoded");
  check_cuda(cudaMallocHost(&h_fp16, sizeof(half) * elems),
             "malloc host fp16");
  check_cuda(cudaMallocHost(&h_i8, elems), "malloc host i8");
  check_cuda(cudaMallocHost(&h_i4, packed4), "malloc host i4");

  fill_half<<<blocks, threads>>>(d_half, elems);
  fill_i8<<<blocks, threads>>>(d_i8, elems);
  fill_i4<<<(packed4 + threads - 1) / threads, threads>>>(d_i4, packed4);
  check_cuda(cudaDeviceSynchronize(), "fill sync");
  check_cuda(cudaMemcpy(h_fp16, d_half, sizeof(half) * elems,
                        cudaMemcpyDeviceToHost),
             "seed fp16 host");
  check_cuda(cudaMemcpy(h_i8, d_i8, elems, cudaMemcpyDeviceToHost),
             "seed i8 host");
  check_cuda(cudaMemcpy(h_i4, d_i4, packed4, cudaMemcpyDeviceToHost),
             "seed i4 host");

  auto encode_fp16 = [&](cudaStream_t stream) {
    check_cuda(cudaMemcpyAsync(h_fp16, d_half, sizeof(half) * elems,
                               cudaMemcpyDeviceToHost, stream),
               "encode fp16 d2h");
  };
  auto encode_i8 = [&](cudaStream_t stream) {
    encode_int8_from_half<<<blocks, threads, 0, stream>>>(
        d_half, d_i8, elems, inv_scale);
    check_cuda(cudaMemcpyAsync(h_i8, d_i8, elems, cudaMemcpyDeviceToHost,
                               stream),
               "encode i8 d2h");
  };
  auto encode_i4 = [&](cudaStream_t stream) {
    encode_int4_from_half<<<(packed4 + threads - 1) / threads, threads, 0,
                            stream>>>(d_half, d_i4, elems, inv_scale);
    check_cuda(cudaMemcpyAsync(h_i4, d_i4, packed4, cudaMemcpyDeviceToHost,
                               stream),
               "encode i4 d2h");
  };
  auto decode_fp16 = [&](cudaStream_t stream) {
    check_cuda(cudaMemcpyAsync(d_decoded, h_fp16, sizeof(half) * elems,
                               cudaMemcpyHostToDevice, stream),
               "decode fp16 h2d");
  };
  auto decode_i8 = [&](cudaStream_t stream) {
    check_cuda(cudaMemcpyAsync(d_i8, h_i8, elems, cudaMemcpyHostToDevice,
                               stream),
               "decode i8 h2d");
    decode_int8_to_half<<<blocks, threads, 0, stream>>>(
        d_i8, d_decoded, elems, scale);
  };
  auto decode_i4 = [&](cudaStream_t stream) {
    check_cuda(cudaMemcpyAsync(d_i4, h_i4, packed4, cudaMemcpyHostToDevice,
                               stream),
               "decode i4 h2d");
    decode_int4_to_half<<<blocks, threads, 0, stream>>>(
        d_i4, d_decoded, elems, scale);
  };

  print_row("encode_d2h", "fp16", shape, elems, sizeof(half) * elems,
            time_cuda(encode_fp16, warmup, iterations));
  print_row("encode_d2h", "int8", shape, elems, elems + sizeof(float),
            time_cuda(encode_i8, warmup, iterations));
  print_row("encode_d2h", "int4", shape, elems, packed4 + sizeof(float),
            time_cuda(encode_i4, warmup, iterations));
  print_row("decode_h2d", "fp16", shape, elems, sizeof(half) * elems,
            time_cuda(decode_fp16, warmup, iterations));
  print_row("decode_h2d", "int8", shape, elems, elems + sizeof(float),
            time_cuda(decode_i8, warmup, iterations));
  print_row("decode_h2d", "int4", shape, elems, packed4 + sizeof(float),
            time_cuda(decode_i4, warmup, iterations));

  cudaFreeHost(h_fp16);
  cudaFreeHost(h_i8);
  cudaFreeHost(h_i4);
  cudaFree(d_half);
  cudaFree(d_i8);
  cudaFree(d_i4);
  cudaFree(d_decoded);
}

}  // namespace

int main(int argc, char** argv) {
  int warmup = 20;
  int iterations = 200;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
      warmup = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--iterations") == 0 && i + 1 < argc) {
      iterations = std::atoi(argv[++i]);
    }
  }

  run_case("rows1_hidden1024", 1024, warmup, iterations);
  run_case("rows1_hidden4096", 4096, warmup, iterations);
  run_case("rows1_hidden6144", 6144, warmup, iterations);
  run_case("rows7_hidden1024", 7 * 1024, warmup, iterations);
  run_case("rows7_hidden4096", 7 * 4096, warmup, iterations);
  run_case("rows7_hidden6144", 7 * 6144, warmup, iterations);
  return 0;
}
