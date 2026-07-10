#include <arpa/inet.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <netinet/tcp.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr size_t kHeaderSize = 16;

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

static uint64_t read_be64(const unsigned char* p) {
  uint64_t value = 0;
  for (int i = 0; i < 8; ++i) {
    value = (value << 8) | static_cast<uint64_t>(p[i]);
  }
  return value;
}

static void write_be64(unsigned char* p, uint64_t value) {
  for (int i = 7; i >= 0; --i) {
    p[i] = static_cast<unsigned char>(value & 0xff);
    value >>= 8;
  }
}

static bool recv_exact(int fd, void* data, size_t size) {
  char* out = static_cast<char*>(data);
  size_t got = 0;
  while (got < size) {
    const ssize_t n = ::recv(fd, out + got, size - got, 0);
    if (n <= 0) {
      return false;
    }
    got += static_cast<size_t>(n);
  }
  return true;
}

static bool send_all(int fd, const void* data, size_t size) {
  const char* in = static_cast<const char*>(data);
  size_t sent = 0;
  while (sent < size) {
    const ssize_t n = ::send(fd, in + sent, size - sent, 0);
    if (n <= 0) {
      return false;
    }
    sent += static_cast<size_t>(n);
  }
  return true;
}

static double now_ms() {
  using clock = std::chrono::steady_clock;
  const auto now = clock::now().time_since_epoch();
  return std::chrono::duration<double, std::milli>(now).count();
}

__global__ void fill_half(half* out, int elems, float value) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < elems) {
    out[idx] = __float2half(value);
  }
}

__global__ void fused_fp16_xa_half_tmp(const half* __restrict__ x,
                                       const half* __restrict__ a,
                                       half* __restrict__ tmp, int rows,
                                       int hidden, int rank) {
  extern __shared__ float smem[];
  const int row = blockIdx.x;
  const int r = blockIdx.y;
  float sum = 0.0f;
  for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
    const float xv = __half2float(x[row * hidden + h]);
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
    packed[pair] =
        static_cast<uint8_t>(q0 & 0x0f) |
        static_cast<uint8_t>((q1 & 0x0f) << 4);
  }
}

static float output_scale_from_half(const half* device_output, int elems,
                                    float max_q) {
  if (elems <= 0) {
    return 1.0f;
  }
  std::vector<half> host_output(static_cast<size_t>(elems));
  check_cuda(cudaMemcpy(host_output.data(), device_output,
                        sizeof(half) * static_cast<size_t>(elems),
                        cudaMemcpyDeviceToHost),
             "copy output scale probe d2h");
  float max_abs = 0.0f;
  for (const half value : host_output) {
    const float abs_value = std::fabs(__half2float(value));
    if (abs_value > max_abs) {
      max_abs = abs_value;
    }
  }
  return max_abs > 0.0f ? max_abs / max_q : 1.0f;
}

struct Buffers {
  size_t input_capacity = 0;
  int row_capacity = 0;
  int in_features = 0;
  int out_features = 0;
  int rank = 0;
  char* input = nullptr;
  half* a = nullptr;
  half* b = nullptr;
  half* tmp = nullptr;
  half* out = nullptr;
  char* encoded = nullptr;
  size_t encoded_capacity = 0;
  char* scratch = nullptr;
  size_t scratch_capacity = 0;
  bool use_real_weights = false;
  int real_in_features = 0;
  int real_out_features = 0;
  int real_rank = 0;
  float weight_scaling = 1.0f;
  std::string real_weight_key;
  std::vector<char> real_a;
  std::vector<char> real_b;
  std::vector<char> real_b_column_major;

  void load_real_weights(const char* a_path, const char* b_path,
                         int new_in_features, int new_out_features,
                         int new_rank, float scaling,
                         const std::string& weight_key = "") {
    if (use_real_weights && real_weight_key == weight_key
        && real_in_features == new_in_features
        && real_out_features == new_out_features && real_rank == new_rank) {
      return;
    }
    std::ifstream a_file(a_path, std::ios::binary);
    std::ifstream b_file(b_path, std::ios::binary);
    if (!a_file || !b_file) {
      std::fprintf(stderr, "failed to open real weight files: %s %s\n",
                   a_path, b_path);
      std::exit(1);
    }
    real_a.assign(std::istreambuf_iterator<char>(a_file),
                  std::istreambuf_iterator<char>());
    real_b.assign(std::istreambuf_iterator<char>(b_file),
                  std::istreambuf_iterator<char>());
    const size_t expected_a =
        sizeof(half) * static_cast<size_t>(new_in_features)
        * static_cast<size_t>(new_rank);
    const size_t expected_b =
        sizeof(half) * static_cast<size_t>(new_out_features)
        * static_cast<size_t>(new_rank);
    if (real_a.size() != expected_a || real_b.size() != expected_b) {
      std::fprintf(stderr,
                   "real weight size mismatch: got A=%zu expected=%zu "
                   "B=%zu expected=%zu\n",
                   real_a.size(), expected_a, real_b.size(), expected_b);
      std::exit(1);
    }
    real_b_column_major.assign(real_b.size(), 0);
    for (int out = 0; out < new_out_features; ++out) {
      for (int r = 0; r < new_rank; ++r) {
        const size_t src =
            (static_cast<size_t>(out) * static_cast<size_t>(new_rank)
             + static_cast<size_t>(r))
            * sizeof(half);
        const size_t dst =
            (static_cast<size_t>(r) * static_cast<size_t>(new_out_features)
             + static_cast<size_t>(out))
            * sizeof(half);
        std::memcpy(real_b_column_major.data() + dst, real_b.data() + src,
                    sizeof(half));
      }
    }
    use_real_weights = true;
    real_in_features = new_in_features;
    real_out_features = new_out_features;
    real_rank = new_rank;
    weight_scaling = scaling;
    real_weight_key = weight_key;
    in_features = 0;
    out_features = 0;
    rank = 0;
  }

  void ensure(int new_rows, int new_in_features, int new_out_features,
              int new_rank, size_t input_bytes, size_t encoded_bytes) {
    const bool shape_changed = new_in_features != in_features
                               || new_out_features != out_features
                               || new_rank != rank;
    if (input_bytes > input_capacity) {
      cudaFree(input);
      check_cuda(cudaMalloc(&input, input_bytes), "malloc input");
      input_capacity = input_bytes;
    }
    if (encoded_bytes > encoded_capacity) {
      cudaFree(encoded);
      check_cuda(cudaMalloc(&encoded, encoded_bytes), "malloc encoded");
      encoded_capacity = encoded_bytes;
    }
    if (shape_changed) {
      cudaFree(a);
      cudaFree(b);
      in_features = new_in_features;
      out_features = new_out_features;
      rank = new_rank;
      check_cuda(cudaMalloc(&a, sizeof(half) * in_features * rank),
                 "malloc a");
      check_cuda(cudaMalloc(&b, sizeof(half) * out_features * rank),
                 "malloc b");
      if (use_real_weights) {
        if (in_features != real_in_features
            || out_features != real_out_features || rank != real_rank) {
          std::fprintf(stderr,
                       "request shape in=%d out=%d rank=%d does not match "
                       "real weights in=%d out=%d rank=%d\n",
                       in_features, out_features, rank, real_in_features,
                       real_out_features, real_rank);
          std::exit(1);
        }
        check_cuda(cudaMemcpy(a, real_a.data(), real_a.size(),
                              cudaMemcpyHostToDevice),
                   "copy real A");
        check_cuda(cudaMemcpy(b, real_b_column_major.data(),
                              real_b_column_major.size(),
                              cudaMemcpyHostToDevice),
                   "copy real B");
        check_cuda(cudaDeviceSynchronize(), "real weight copy sync");
      } else {
        const int threads = 256;
        const int a_blocks =
            (in_features * rank + threads - 1) / threads;
        const int b_blocks =
            (out_features * rank + threads - 1) / threads;
        fill_half<<<a_blocks, threads>>>(a, in_features * rank, 0.001f);
        fill_half<<<b_blocks, threads>>>(b, out_features * rank, 0.001f);
        check_cuda(cudaDeviceSynchronize(), "weight fill sync");
      }
    }
    if (new_rows > row_capacity || shape_changed) {
      cudaFree(tmp);
      cudaFree(out);
      row_capacity = new_rows;
      check_cuda(cudaMalloc(&tmp, sizeof(half) * row_capacity * rank),
                 "malloc tmp");
      check_cuda(cudaMalloc(&out, sizeof(half) * row_capacity * out_features),
                 "malloc out");
    }
  }

  void ensure_scratch(size_t scratch_bytes) {
    if (scratch_bytes > scratch_capacity) {
      cudaFree(scratch);
      check_cuda(cudaMalloc(&scratch, scratch_bytes), "malloc scratch");
      scratch_capacity = scratch_bytes;
    }
  }

  ~Buffers() {
    cudaFree(input);
    cudaFree(a);
    cudaFree(b);
    cudaFree(tmp);
    cudaFree(out);
    cudaFree(encoded);
    cudaFree(scratch);
  }
};

struct RunMeta {
  double compute_ms = 0.0;
  double h2d_ms = 0.0;
  double fused_xa_ms = 0.0;
  double b_ms = 0.0;
  double encode_ms = 0.0;
  double parse_ms = 0.0;
  double segment_compute_ms = 0.0;
  double response_body_build_ms = 0.0;
  double response_pack_ms = 0.0;
  size_t delta_bytes = 0;
  const char* backend = "cuda_fused_xa_cublas_b";
};

struct CoalescedSegment {
  int in_features = 0;
  int out_features = 0;
  int rank = 0;
  int batch = 0;
  int block_size = 0;
  int dtype = 0;
  uint64_t bytes = 0;
  const char* payload = nullptr;
};

struct StageResponseSlice {
  int start = 0;
  int end = 0;
  int dtype = 0;
};

struct StageBatchSegment {
  int index = 0;
  int in_features = 0;
  int out_features = 0;
  int rank = 0;
  int batch = 0;
  int block_size = 1;
  int dtype = 0;
  int response_dtype = 0;
  int rows = 0;
  uint64_t bytes = 0;
  std::string layer_name;
  std::vector<StageResponseSlice> response_slices;
  const char* payload = nullptr;
};

struct StageWeightEntry {
  int layer = 0;
  std::string module;
  std::string layer_name;
  std::string a_path;
  std::string b_path;
  int in_features = 0;
  int out_features = 0;
  int rank = 0;
  float scaling = 1.0f;
};

static float read_f32(const char* p) {
  float value = 0.0f;
  std::memcpy(&value, p, sizeof(float));
  return value;
}

static void append_be64(std::vector<char>* out, uint64_t value) {
  unsigned char buf[8];
  write_be64(buf, value);
  out->insert(out->end(), reinterpret_cast<char*>(buf),
              reinterpret_cast<char*>(buf) + sizeof(buf));
}

static std::string json_escape(const std::string& value) {
  std::string out;
  out.reserve(value.size());
  for (const char c : value) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(c);
    } else if (c == '\n') {
      out += "\\n";
    } else {
      out.push_back(c);
    }
  }
  return out;
}

static size_t json_find_key(const std::string& json, const char* key,
                            size_t start = 0) {
  const std::string needle = std::string("\"") + key + "\"";
  return json.find(needle, start);
}

static uint64_t json_u64(const std::string& json, const char* key,
                         size_t start = 0) {
  const size_t key_pos = json_find_key(json, key, start);
  if (key_pos == std::string::npos) {
    throw std::runtime_error(std::string("missing json key: ") + key);
  }
  size_t colon = json.find(':', key_pos);
  if (colon == std::string::npos) {
    throw std::runtime_error(std::string("missing json colon: ") + key);
  }
  ++colon;
  while (colon < json.size()
         && std::isspace(static_cast<unsigned char>(json[colon]))) {
    ++colon;
  }
  size_t end = colon;
  while (end < json.size()
         && std::isdigit(static_cast<unsigned char>(json[end]))) {
    ++end;
  }
  if (end == colon) {
    throw std::runtime_error(std::string("json key is not integer: ") + key);
  }
  return std::strtoull(json.c_str() + colon, nullptr, 10);
}

static uint64_t json_optional_u64(const std::string& json, const char* key,
                                  size_t start, uint64_t default_value) {
  if (json_find_key(json, key, start) == std::string::npos) {
    return default_value;
  }
  return json_u64(json, key, start);
}

static double json_f64(const std::string& json, const char* key,
                       size_t start = 0, double default_value = 0.0) {
  const size_t key_pos = json_find_key(json, key, start);
  if (key_pos == std::string::npos) {
    return default_value;
  }
  size_t colon = json.find(':', key_pos);
  if (colon == std::string::npos) {
    throw std::runtime_error(std::string("missing json colon: ") + key);
  }
  ++colon;
  while (colon < json.size()
         && std::isspace(static_cast<unsigned char>(json[colon]))) {
    ++colon;
  }
  char* end = nullptr;
  const double value = std::strtod(json.c_str() + colon, &end);
  if (end == json.c_str() + colon) {
    throw std::runtime_error(std::string("json key is not number: ") + key);
  }
  return value;
}

static std::string json_string(const std::string& json, const char* key,
                               size_t start = 0) {
  const size_t key_pos = json_find_key(json, key, start);
  if (key_pos == std::string::npos) {
    throw std::runtime_error(std::string("missing json key: ") + key);
  }
  size_t colon = json.find(':', key_pos);
  if (colon == std::string::npos) {
    throw std::runtime_error(std::string("missing json colon: ") + key);
  }
  ++colon;
  while (colon < json.size()
         && std::isspace(static_cast<unsigned char>(json[colon]))) {
    ++colon;
  }
  if (colon >= json.size() || json[colon] != '"') {
    throw std::runtime_error(std::string("json key is not string: ") + key);
  }
  ++colon;
  std::string out;
  while (colon < json.size()) {
    const char c = json[colon++];
    if (c == '"') {
      return out;
    }
    if (c == '\\' && colon < json.size()) {
      out.push_back(json[colon++]);
    } else {
      out.push_back(c);
    }
  }
  throw std::runtime_error(std::string("unterminated json string: ") + key);
}

static std::string json_optional_string(const std::string& json,
                                        const char* key,
                                        size_t start = 0,
                                        const std::string& default_value = "") {
  if (json_find_key(json, key, start) == std::string::npos) {
    return default_value;
  }
  return json_string(json, key, start);
}

static size_t json_object_end(const std::string& json, size_t object_start) {
  int depth = 0;
  bool in_string = false;
  bool escaped = false;
  for (size_t i = object_start; i < json.size(); ++i) {
    const char c = json[i];
    if (in_string) {
      if (escaped) {
        escaped = false;
      } else if (c == '\\') {
        escaped = true;
      } else if (c == '"') {
        in_string = false;
      }
      continue;
    }
    if (c == '"') {
      in_string = true;
    } else if (c == '{') {
      ++depth;
    } else if (c == '}') {
      --depth;
      if (depth == 0) {
        return i + 1;
      }
    }
  }
  throw std::runtime_error("unterminated json object");
}

static size_t json_array_end(const std::string& json, size_t array_start) {
  int depth = 0;
  bool in_string = false;
  bool escaped = false;
  for (size_t i = array_start; i < json.size(); ++i) {
    const char c = json[i];
    if (in_string) {
      if (escaped) {
        escaped = false;
      } else if (c == '\\') {
        escaped = true;
      } else if (c == '"') {
        in_string = false;
      }
      continue;
    }
    if (c == '"') {
      in_string = true;
    } else if (c == '[') {
      ++depth;
    } else if (c == ']') {
      --depth;
      if (depth == 0) {
        return i + 1;
      }
    }
  }
  throw std::runtime_error("unterminated json array");
}

static int dtype_id_from_wire_dtype(const std::string& dtype) {
  if (dtype == "fp16" || dtype == "float16" || dtype == "half") {
    return 0;
  }
  if (dtype == "int8" || dtype == "i8") {
    return 1;
  }
  if (dtype == "int4" || dtype == "i4") {
    return 2;
  }
  throw std::runtime_error("unsupported response slice dtype: " + dtype);
}

static std::vector<StageResponseSlice> json_response_slices(
    const std::string& json) {
  const size_t key_pos = json_find_key(json, "response_slices");
  if (key_pos == std::string::npos) {
    return {};
  }
  const size_t array_start = json.find('[', key_pos);
  if (array_start == std::string::npos) {
    throw std::runtime_error("response_slices is not an array");
  }
  const size_t array_end = json_array_end(json, array_start);
  std::vector<StageResponseSlice> slices;
  size_t pos = array_start + 1;
  while (pos < array_end) {
    pos = json.find('{', pos);
    if (pos == std::string::npos || pos >= array_end) {
      break;
    }
    const size_t object_end = json_object_end(json, pos);
    const std::string object = json.substr(pos, object_end - pos);
    StageResponseSlice slice;
    slice.start = static_cast<int>(json_u64(object, "start"));
    slice.end = static_cast<int>(json_u64(object, "end"));
    if (json_find_key(object, "response_dtype_id") != std::string::npos) {
      slice.dtype = static_cast<int>(json_u64(object, "response_dtype_id"));
    } else {
      slice.dtype = dtype_id_from_wire_dtype(
          json_string(object, "response_wire_dtype"));
    }
    if (slice.start < 0 || slice.end <= slice.start) {
      throw std::runtime_error("invalid response slice range");
    }
    slices.push_back(slice);
    pos = object_end;
  }
  return slices;
}

static std::string path_join(const std::string& dir, const std::string& file) {
  if (file.empty() || (!file.empty() && file[0] == '/')) {
    return file;
  }
  if (dir.empty()) {
    return file;
  }
  if (dir.back() == '/') {
    return dir + file;
  }
  return dir + "/" + file;
}

static std::string module_from_layer_name(const std::string& layer_name) {
  const size_t pos = layer_name.rfind('.');
  if (pos == std::string::npos || pos + 1 >= layer_name.size()) {
    return layer_name;
  }
  return layer_name.substr(pos + 1);
}

static int layer_index_from_layer_name(const std::string& layer_name) {
  const std::string needle = ".layers.";
  size_t pos = layer_name.find(needle);
  if (pos == std::string::npos) {
    return -1;
  }
  pos += needle.size();
  size_t end = pos;
  while (end < layer_name.size()
         && std::isdigit(static_cast<unsigned char>(layer_name[end]))) {
    ++end;
  }
  if (end == pos) {
    return -1;
  }
  return std::atoi(layer_name.c_str() + pos);
}

static std::vector<StageWeightEntry> load_stage_weight_manifest(
    const char* manifest_path, const char* weight_dir) {
  std::ifstream manifest_file(manifest_path);
  if (!manifest_file) {
    std::fprintf(stderr, "failed to open stage weight manifest: %s\n",
                 manifest_path);
    std::exit(1);
  }
  const std::string manifest(
      (std::istreambuf_iterator<char>(manifest_file)),
      std::istreambuf_iterator<char>());
  std::vector<StageWeightEntry> entries;
  size_t search_pos = manifest.find("\"entries\"");
  if (search_pos == std::string::npos) {
    throw std::runtime_error("stage weight manifest missing entries");
  }
  while (true) {
    search_pos = manifest.find('{', search_pos);
    if (search_pos == std::string::npos) {
      break;
    }
    const size_t object_end = json_object_end(manifest, search_pos);
    const std::string object = manifest.substr(search_pos,
                                               object_end - search_pos);
    search_pos = object_end;
    if (json_find_key(object, "module") == std::string::npos
        || json_find_key(object, "rank") == std::string::npos
        || json_find_key(object, "a") == std::string::npos
        || json_find_key(object, "b") == std::string::npos) {
      continue;
    }
    StageWeightEntry entry;
    entry.layer = static_cast<int>(json_u64(object, "layer"));
    entry.module = json_string(object, "module");
    entry.layer_name = json_optional_string(object, "layer_name");
    entry.in_features = static_cast<int>(json_u64(object, "in_features"));
    entry.out_features = static_cast<int>(json_u64(object, "out_features"));
    entry.rank = static_cast<int>(json_u64(object, "rank"));
    entry.scaling = static_cast<float>(json_f64(object, "scaling", 0, 1.0));

    const size_t a_pos = json_find_key(object, "a");
    const size_t a_obj_start = object.find('{', a_pos);
    const size_t a_obj_end = json_object_end(object, a_obj_start);
    const std::string a_object =
        object.substr(a_obj_start, a_obj_end - a_obj_start);
    const size_t b_pos = json_find_key(object, "b", a_obj_end);
    const size_t b_obj_start = object.find('{', b_pos);
    const size_t b_obj_end = json_object_end(object, b_obj_start);
    const std::string b_object =
        object.substr(b_obj_start, b_obj_end - b_obj_start);
    entry.a_path = path_join(weight_dir ? weight_dir : "",
                             json_string(a_object, "file"));
    entry.b_path = path_join(weight_dir ? weight_dir : "",
                             json_string(b_object, "file"));
    entries.push_back(entry);
  }
  return entries;
}

static const StageWeightEntry* find_stage_weight_entry(
    const std::vector<StageWeightEntry>& entries,
    const StageBatchSegment& segment) {
  const int layer = layer_index_from_layer_name(segment.layer_name);
  const std::string module = module_from_layer_name(segment.layer_name);
  for (const StageWeightEntry& entry : entries) {
    const bool layer_match =
        !entry.layer_name.empty() ? entry.layer_name == segment.layer_name
                                  : entry.layer == layer;
    if (layer_match && entry.module == module
        && entry.in_features == segment.in_features
        && entry.out_features == segment.out_features
        && entry.rank == segment.rank) {
      return &entry;
    }
  }
  return nullptr;
}

static std::string stage_weight_key(const StageWeightEntry& entry) {
  return entry.a_path + "|" + entry.b_path;
}

static Buffers& stage_weight_buffer_for(std::vector<Buffers>& buffers,
                                        const StageWeightEntry& entry) {
  const std::string weight_key = stage_weight_key(entry);
  for (Buffers& buffer : buffers) {
    if (buffer.use_real_weights && buffer.real_weight_key == weight_key) {
      return buffer;
    }
  }
  buffers.emplace_back();
  buffers.back().load_real_weights(
      entry.a_path.c_str(), entry.b_path.c_str(), entry.in_features,
      entry.out_features, entry.rank, entry.scaling, weight_key);
  return buffers.back();
}

static void prewarm_stage_weight_buffers(
    std::vector<Buffers>& buffers,
    const std::vector<StageWeightEntry>& entries) {
  buffers.reserve(buffers.size() + entries.size());
  for (const StageWeightEntry& entry : entries) {
    Buffers& buffer = stage_weight_buffer_for(buffers, entry);
    const size_t input_bytes =
        sizeof(half) * static_cast<size_t>(entry.in_features);
    const size_t encoded_bytes =
        sizeof(half) * static_cast<size_t>(entry.out_features);
    buffer.ensure(1, entry.in_features, entry.out_features, entry.rank,
                  input_bytes, encoded_bytes);
  }
}

static size_t activation_bytes_for(int rows, int hidden, int dtype_id) {
  const int elems = rows * hidden;
  if (dtype_id == 0) {
    return sizeof(half) * static_cast<size_t>(elems);
  }
  if (dtype_id == 1) {
    return static_cast<size_t>(elems) + sizeof(float);
  }
  if (dtype_id == 2) {
    return (static_cast<size_t>(elems) + 1) / 2 + sizeof(float);
  }
  std::fprintf(stderr, "unsupported dtype_id %d\n", dtype_id);
  std::exit(1);
}

static size_t delta_bytes_for(int rows, int hidden, int dtype_id) {
  return activation_bytes_for(rows, hidden, dtype_id);
}

static size_t raw_delta_bytes_for(int rows, int hidden, int dtype_id) {
  const int elems = rows * hidden;
  if (dtype_id == 0) {
    return sizeof(half) * static_cast<size_t>(elems);
  }
  if (dtype_id == 1) {
    return static_cast<size_t>(elems);
  }
  if (dtype_id == 2) {
    return (static_cast<size_t>(elems) + 1) / 2;
  }
  std::fprintf(stderr, "unsupported dtype_id %d\n", dtype_id);
  std::exit(1);
}

static RunMeta run_cuda(Buffers& buffers, cublasHandle_t handle,
                        const char* activation_payload, int in_features,
                        int out_features, int rank, int batch, int block_size,
                        int dtype_id, int response_dtype_id,
                        std::vector<char>* delta) {
  const int rows = batch * block_size;
  const int input_elems = rows * in_features;
  const int output_elems = rows * out_features;
  const size_t input_packed4 =
      (static_cast<size_t>(input_elems) + 1) / 2;
  const size_t output_packed4 =
      (static_cast<size_t>(output_elems) + 1) / 2;
  size_t activation_bytes = 0;
  float scale = 1.0f;
  if (dtype_id == 0) {
    activation_bytes = sizeof(half) * static_cast<size_t>(input_elems);
  } else if (dtype_id == 1) {
    activation_bytes = static_cast<size_t>(input_elems);
    scale = read_f32(activation_payload + activation_bytes);
  } else if (dtype_id == 2) {
    activation_bytes = input_packed4;
    scale = read_f32(activation_payload + activation_bytes);
  } else {
    std::fprintf(stderr, "unsupported dtype_id %d\n", dtype_id);
    std::exit(1);
  }

  size_t delta_payload_bytes = 0;
  if (response_dtype_id == 0) {
    delta_payload_bytes = sizeof(half) * static_cast<size_t>(output_elems);
  } else if (response_dtype_id == 1) {
    delta_payload_bytes = static_cast<size_t>(output_elems) + sizeof(float);
  } else if (response_dtype_id == 2) {
    delta_payload_bytes = output_packed4 + sizeof(float);
  } else {
    std::fprintf(stderr, "unsupported response dtype_id %d\n",
                 response_dtype_id);
    std::exit(1);
  }
  buffers.ensure(rows, in_features, out_features, rank, activation_bytes,
                 delta_payload_bytes);
  delta->assign(delta_payload_bytes, 0);

  RunMeta meta;
  if (buffers.use_real_weights) {
    meta.backend = "cuda_real_weight_fused_xa_cublas_b";
  }
  meta.delta_bytes = delta_payload_bytes;
  const double total_start = now_ms();

  double phase_start = now_ms();
  check_cuda(cudaMemcpy(buffers.input, activation_payload, activation_bytes,
                        cudaMemcpyHostToDevice),
             "copy activation h2d");
  check_cuda(cudaDeviceSynchronize(), "h2d sync");
  meta.h2d_ms = now_ms() - phase_start;

  const int threads = 256;
  const size_t shmem = sizeof(float) * threads;
  dim3 fused_grid(rows, rank);
  phase_start = now_ms();
  if (dtype_id == 0) {
    fused_fp16_xa_half_tmp<<<fused_grid, threads, shmem>>>(
        reinterpret_cast<half*>(buffers.input), buffers.a, buffers.tmp, rows,
        in_features, rank);
  } else if (dtype_id == 1) {
    fused_int8_xa_half_tmp<<<fused_grid, threads, shmem>>>(
        reinterpret_cast<int8_t*>(buffers.input), buffers.a, buffers.tmp, rows,
        in_features, rank, scale);
  } else {
    fused_int4_xa_half_tmp<<<fused_grid, threads, shmem>>>(
        reinterpret_cast<uint8_t*>(buffers.input), buffers.a, buffers.tmp, rows,
        in_features, rank, scale);
  }
  check_cuda(cudaDeviceSynchronize(), "fused xa sync");
  meta.fused_xa_ms = now_ms() - phase_start;

  const float alpha = buffers.weight_scaling;
  const float beta = 0.0f;
  phase_start = now_ms();
  check_cublas(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, out_features,
                            rows, rank, &alpha, buffers.b, CUDA_R_16F,
                            out_features,
                            buffers.tmp, CUDA_R_16F, rank, &beta, buffers.out,
                            CUDA_R_16F, out_features, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "cublas B projection");
  check_cuda(cudaDeviceSynchronize(), "B projection sync");
  meta.b_ms = now_ms() - phase_start;

  phase_start = now_ms();
  if (response_dtype_id == 0) {
    check_cuda(cudaMemcpy(delta->data(), buffers.out, delta_payload_bytes,
                          cudaMemcpyDeviceToHost),
               "copy fp16 delta d2h");
  } else if (response_dtype_id == 1) {
    const float out_scale = output_scale_from_half(buffers.out, output_elems,
                                                   127.0f);
    const float inv_scale = 1.0f / out_scale;
    const int blocks = (output_elems + threads - 1) / threads;
    encode_int8_from_half<<<blocks, threads>>>(
        buffers.out, reinterpret_cast<int8_t*>(buffers.encoded), output_elems,
        inv_scale);
    check_cuda(cudaMemcpy(delta->data(), buffers.encoded, output_elems,
                          cudaMemcpyDeviceToHost),
               "copy int8 delta d2h");
    std::memcpy(delta->data() + output_elems, &out_scale, sizeof(float));
  } else {
    const float out_scale = output_scale_from_half(buffers.out, output_elems,
                                                   7.0f);
    const float inv_scale = 1.0f / out_scale;
    const int blocks =
        (static_cast<int>(output_packed4) + threads - 1) / threads;
    encode_int4_from_half<<<blocks, threads>>>(
        buffers.out, reinterpret_cast<uint8_t*>(buffers.encoded), output_elems,
        inv_scale);
    check_cuda(cudaMemcpy(delta->data(), buffers.encoded, output_packed4,
                          cudaMemcpyDeviceToHost),
               "copy int4 delta d2h");
    std::memcpy(delta->data() + output_packed4, &out_scale, sizeof(float));
  }
  check_cuda(cudaDeviceSynchronize(), "encode sync");
  meta.encode_ms = now_ms() - phase_start;

  meta.compute_ms = now_ms() - total_start;
  return meta;
}

static RunMeta run_cuda_response_slices(
    Buffers& buffers, cublasHandle_t handle, const char* activation_payload,
    int in_features, int out_features, int rank, int batch, int block_size,
    int dtype_id, const std::vector<StageResponseSlice>& response_slices,
    std::vector<char>* delta) {
  const int rows = batch * block_size;
  const int input_elems = rows * in_features;
  const size_t input_packed4 =
      (static_cast<size_t>(input_elems) + 1) / 2;
  size_t activation_bytes = 0;
  float scale = 1.0f;
  if (dtype_id == 0) {
    activation_bytes = sizeof(half) * static_cast<size_t>(input_elems);
  } else if (dtype_id == 1) {
    activation_bytes = static_cast<size_t>(input_elems);
    scale = read_f32(activation_payload + activation_bytes);
  } else if (dtype_id == 2) {
    activation_bytes = input_packed4;
    scale = read_f32(activation_payload + activation_bytes);
  } else {
    std::fprintf(stderr, "unsupported dtype_id %d\n", dtype_id);
    std::exit(1);
  }

  size_t max_delta_bytes = 0;
  size_t max_scratch_bytes = 0;
  for (const StageResponseSlice& slice : response_slices) {
    if (slice.start < 0 || slice.end > out_features
        || slice.end <= slice.start) {
      std::fprintf(stderr,
                   "invalid response slice [%d, %d) for output width %d\n",
                   slice.start, slice.end, out_features);
      std::exit(1);
    }
    const int slice_width = slice.end - slice.start;
    max_delta_bytes = std::max(
        max_delta_bytes, delta_bytes_for(rows, slice_width, slice.dtype));
    max_scratch_bytes = std::max(
        max_scratch_bytes,
        sizeof(half) * static_cast<size_t>(rows) * slice_width);
  }

  buffers.ensure(rows, in_features, out_features, rank, activation_bytes,
                 max_delta_bytes);
  buffers.ensure_scratch(max_scratch_bytes);

  RunMeta meta;
  if (buffers.use_real_weights) {
    meta.backend = "cuda_real_weight_fused_xa_cublas_b_response_slices";
  } else {
    meta.backend = "cuda_fused_xa_cublas_b_response_slices";
  }
  const double total_start = now_ms();

  double phase_start = now_ms();
  check_cuda(cudaMemcpy(buffers.input, activation_payload, activation_bytes,
                        cudaMemcpyHostToDevice),
             "copy activation h2d");
  check_cuda(cudaDeviceSynchronize(), "h2d sync");
  meta.h2d_ms = now_ms() - phase_start;

  const int threads = 256;
  const size_t shmem = sizeof(float) * threads;
  dim3 fused_grid(rows, rank);
  phase_start = now_ms();
  if (dtype_id == 0) {
    fused_fp16_xa_half_tmp<<<fused_grid, threads, shmem>>>(
        reinterpret_cast<half*>(buffers.input), buffers.a, buffers.tmp, rows,
        in_features, rank);
  } else if (dtype_id == 1) {
    fused_int8_xa_half_tmp<<<fused_grid, threads, shmem>>>(
        reinterpret_cast<int8_t*>(buffers.input), buffers.a, buffers.tmp, rows,
        in_features, rank, scale);
  } else {
    fused_int4_xa_half_tmp<<<fused_grid, threads, shmem>>>(
        reinterpret_cast<uint8_t*>(buffers.input), buffers.a, buffers.tmp, rows,
        in_features, rank, scale);
  }
  check_cuda(cudaDeviceSynchronize(), "fused xa sync");
  meta.fused_xa_ms = now_ms() - phase_start;

  const float alpha = buffers.weight_scaling;
  const float beta = 0.0f;
  phase_start = now_ms();
  check_cublas(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, out_features,
                            rows, rank, &alpha, buffers.b, CUDA_R_16F,
                            out_features, buffers.tmp, CUDA_R_16F, rank,
                            &beta, buffers.out, CUDA_R_16F, out_features,
                            CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "cublas B projection");
  check_cuda(cudaDeviceSynchronize(), "B projection sync");
  meta.b_ms = now_ms() - phase_start;

  phase_start = now_ms();
  std::vector<char> body;
  append_be64(&body, response_slices.size());
  for (const StageResponseSlice& slice : response_slices) {
    const int slice_width = slice.end - slice.start;
    const int slice_elems = rows * slice_width;
    const size_t raw_bytes =
        raw_delta_bytes_for(rows, slice_width, slice.dtype);
    const size_t payload_bytes =
        delta_bytes_for(rows, slice_width, slice.dtype);
    append_be64(&body, static_cast<uint64_t>(slice.start));
    append_be64(&body, static_cast<uint64_t>(slice.end));
    append_be64(&body, static_cast<uint64_t>(slice.dtype));
    append_be64(&body, static_cast<uint64_t>(payload_bytes));
    const size_t payload_start = body.size();
    body.resize(payload_start + payload_bytes);
    char* payload_out = body.data() + payload_start;
    half* scratch_half = reinterpret_cast<half*>(buffers.scratch);
    check_cuda(cudaMemcpy2D(
                   scratch_half, sizeof(half) * slice_width,
                   buffers.out + slice.start, sizeof(half) * out_features,
                   sizeof(half) * slice_width, rows, cudaMemcpyDeviceToDevice),
               "copy response slice d2d");
    if (slice.dtype == 0) {
      check_cuda(cudaMemcpy(payload_out, scratch_half, raw_bytes,
                            cudaMemcpyDeviceToHost),
                 "copy fp16 response slice d2h");
    } else if (slice.dtype == 1) {
      const float out_scale = output_scale_from_half(scratch_half, slice_elems,
                                                     127.0f);
      const float inv_scale = 1.0f / out_scale;
      const int blocks = (slice_elems + threads - 1) / threads;
      encode_int8_from_half<<<blocks, threads>>>(
          scratch_half, reinterpret_cast<int8_t*>(buffers.encoded),
          slice_elems, inv_scale);
      check_cuda(cudaMemcpy(payload_out, buffers.encoded, raw_bytes,
                            cudaMemcpyDeviceToHost),
                 "copy int8 response slice d2h");
      std::memcpy(payload_out + raw_bytes, &out_scale, sizeof(float));
    } else if (slice.dtype == 2) {
      const float out_scale = output_scale_from_half(scratch_half, slice_elems,
                                                     7.0f);
      const float inv_scale = 1.0f / out_scale;
      const int blocks =
          (static_cast<int>(raw_bytes) + threads - 1) / threads;
      encode_int4_from_half<<<blocks, threads>>>(
          scratch_half, reinterpret_cast<uint8_t*>(buffers.encoded),
          slice_elems, inv_scale);
      check_cuda(cudaMemcpy(payload_out, buffers.encoded, raw_bytes,
                            cudaMemcpyDeviceToHost),
                 "copy int4 response slice d2h");
      std::memcpy(payload_out + raw_bytes, &out_scale, sizeof(float));
    } else {
      std::fprintf(stderr, "unsupported response slice dtype %d\n",
                   slice.dtype);
      std::exit(1);
    }
  }
  check_cuda(cudaDeviceSynchronize(), "response slice encode sync");
  meta.encode_ms = now_ms() - phase_start;
  meta.delta_bytes = body.size();
  meta.compute_ms = now_ms() - total_start;
  *delta = std::move(body);
  return meta;
}

struct MixedSegment {
  int dtype = 0;
  int rows = 0;
  uint64_t bytes = 0;
  int row_offset = 0;
  size_t delta_offset = 0;
  size_t delta_bytes = 0;
  size_t raw_delta_bytes = 0;
  const char* payload = nullptr;
};

static RunMeta run_mixed_cuda(Buffers& buffers, cublasHandle_t handle,
                              const char* activation_payload, int in_features,
                              int out_features, int rank, int batch,
                              int block_size, std::vector<char>* delta) {
  const int rows = batch * block_size;
  const char* cursor = activation_payload;
  const uint64_t segments =
      read_be64(reinterpret_cast<const unsigned char*>(cursor));
  cursor += 8;

  std::vector<char> body;
  append_be64(&body, segments);
  RunMeta total;
  total.backend = "cuda_mixed_fused_xa_cublas_b";
  const double start = now_ms();
  int seen_rows = 0;

  for (uint64_t i = 0; i < segments; ++i) {
    const auto* header = reinterpret_cast<const unsigned char*>(cursor);
    const int segment_dtype = static_cast<int>(read_be64(header));
    const int segment_rows = static_cast<int>(read_be64(header + 8));
    const uint64_t segment_bytes = read_be64(header + 16);
    cursor += 24;

    std::vector<char> segment_delta;
    RunMeta meta = run_cuda(buffers, handle, cursor, in_features,
                            out_features, rank,
                            segment_rows, 1, segment_dtype, segment_dtype,
                            &segment_delta);
    cursor += segment_bytes;
    seen_rows += segment_rows;

    total.h2d_ms += meta.h2d_ms;
    total.fused_xa_ms += meta.fused_xa_ms;
    total.b_ms += meta.b_ms;
    total.encode_ms += meta.encode_ms;
    append_be64(&body, static_cast<uint64_t>(segment_dtype));
    append_be64(&body, static_cast<uint64_t>(segment_rows));
    append_be64(&body, static_cast<uint64_t>(segment_delta.size()));
    body.insert(body.end(), segment_delta.begin(), segment_delta.end());
  }

  if (seen_rows != rows) {
    std::fprintf(stderr, "mixed rows mismatch: got %d expected %d\n", seen_rows,
                 rows);
    std::exit(1);
  }
  total.compute_ms = now_ms() - start;
  total.delta_bytes = body.size();
  *delta = std::move(body);
  return total;
}

static RunMeta run_mixed_cuda_grouped(Buffers& buffers, cublasHandle_t handle,
                                      const char* activation_payload,
                                      int in_features, int out_features,
                                      int rank, int batch, int block_size,
                                      bool direct_body_encode,
                                      std::vector<char>* delta) {
  const int rows = batch * block_size;
  const char* cursor = activation_payload;
  const uint64_t segments =
      read_be64(reinterpret_cast<const unsigned char*>(cursor));
  cursor += 8;

  std::vector<MixedSegment> parsed;
  parsed.reserve(static_cast<size_t>(segments));
  int seen_rows = 0;
  size_t max_activation_bytes = 0;
  size_t total_raw_delta_bytes = 0;
  for (uint64_t i = 0; i < segments; ++i) {
    const auto* header = reinterpret_cast<const unsigned char*>(cursor);
    MixedSegment segment;
    segment.dtype = static_cast<int>(read_be64(header));
    segment.rows = static_cast<int>(read_be64(header + 8));
    segment.bytes = read_be64(header + 16);
    segment.row_offset = seen_rows;
    cursor += 24;
    segment.payload = cursor;
    const size_t expected_bytes =
        activation_bytes_for(segment.rows, in_features, segment.dtype);
    if (segment.bytes != expected_bytes) {
      std::fprintf(stderr,
                   "mixed segment bytes mismatch: got %llu expected %zu\n",
                   static_cast<unsigned long long>(segment.bytes),
                   expected_bytes);
      std::exit(1);
    }
    max_activation_bytes = std::max(max_activation_bytes, expected_bytes);
    segment.raw_delta_bytes = raw_delta_bytes_for(segment.rows, out_features,
                                                  segment.dtype);
    segment.delta_bytes = delta_bytes_for(segment.rows, out_features,
                                          segment.dtype);
    segment.delta_offset = total_raw_delta_bytes;
    total_raw_delta_bytes += segment.raw_delta_bytes;
    seen_rows += segment.rows;
    cursor += segment.bytes;
    parsed.push_back(segment);
  }

  if (seen_rows != rows) {
    std::fprintf(stderr, "mixed rows mismatch: got %d expected %d\n", seen_rows,
                 rows);
    std::exit(1);
  }

  buffers.ensure(rows, in_features, out_features, rank, max_activation_bytes,
                 total_raw_delta_bytes);

  RunMeta total;
  if (buffers.use_real_weights) {
    total.backend =
        direct_body_encode
            ? "cuda_real_weight_mixed_grouped_xa_single_cublas_b_direct_encode"
            : "cuda_real_weight_mixed_grouped_xa_single_cublas_b";
  } else {
    total.backend = direct_body_encode
                        ? "cuda_mixed_grouped_xa_single_cublas_b_direct_encode"
                        : "cuda_mixed_grouped_xa_single_cublas_b";
  }
  const double start = now_ms();
  const int threads = 256;
  const size_t shmem = sizeof(float) * threads;
  double phase_start = 0.0;

  for (const MixedSegment& segment : parsed) {
    size_t payload_bytes = 0;
    float scale = 1.0f;
    const int input_elems = segment.rows * in_features;
    const size_t input_packed4 =
        (static_cast<size_t>(input_elems) + 1) / 2;
    if (segment.dtype == 0) {
      payload_bytes = sizeof(half) * static_cast<size_t>(input_elems);
    } else if (segment.dtype == 1) {
      payload_bytes = static_cast<size_t>(input_elems);
      scale = read_f32(segment.payload + payload_bytes);
    } else if (segment.dtype == 2) {
      payload_bytes = input_packed4;
      scale = read_f32(segment.payload + payload_bytes);
    } else {
      std::fprintf(stderr, "unsupported mixed dtype_id %d\n", segment.dtype);
      std::exit(1);
    }

    phase_start = now_ms();
    check_cuda(cudaMemcpy(buffers.input, segment.payload, payload_bytes,
                          cudaMemcpyHostToDevice),
               "copy mixed activation h2d");
    total.h2d_ms += now_ms() - phase_start;

    dim3 fused_grid(segment.rows, rank);
    half* tmp_offset = buffers.tmp + segment.row_offset * rank;
    phase_start = now_ms();
    if (segment.dtype == 0) {
      fused_fp16_xa_half_tmp<<<fused_grid, threads, shmem>>>(
          reinterpret_cast<half*>(buffers.input), buffers.a, tmp_offset,
          segment.rows, in_features, rank);
    } else if (segment.dtype == 1) {
      fused_int8_xa_half_tmp<<<fused_grid, threads, shmem>>>(
          reinterpret_cast<int8_t*>(buffers.input), buffers.a, tmp_offset,
          segment.rows, in_features, rank, scale);
    } else {
      fused_int4_xa_half_tmp<<<fused_grid, threads, shmem>>>(
          reinterpret_cast<uint8_t*>(buffers.input), buffers.a, tmp_offset,
          segment.rows, in_features, rank, scale);
    }
    total.fused_xa_ms += now_ms() - phase_start;
  }

  phase_start = now_ms();
  check_cuda(cudaDeviceSynchronize(), "mixed grouped xa sync");
  total.fused_xa_ms += now_ms() - phase_start;

  const float alpha = buffers.weight_scaling;
  const float beta = 0.0f;
  phase_start = now_ms();
  check_cublas(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, out_features,
                            rows, rank, &alpha, buffers.b, CUDA_R_16F,
                            out_features,
                            buffers.tmp, CUDA_R_16F, rank, &beta, buffers.out,
                            CUDA_R_16F, out_features, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "mixed grouped cublas B projection");
  check_cuda(cudaDeviceSynchronize(), "mixed grouped B projection sync");
  total.b_ms = now_ms() - phase_start;

  size_t body_capacity = 8 + static_cast<size_t>(segments) * 24;
  for (const MixedSegment& segment : parsed) {
    body_capacity += segment.delta_bytes;
  }
  std::vector<char> body;
  body.reserve(body_capacity);
  append_be64(&body, segments);
  phase_start = now_ms();
  for (const MixedSegment& segment : parsed) {
    const int output_elems = segment.rows * out_features;
    const size_t output_packed4 =
        (static_cast<size_t>(output_elems) + 1) / 2;
    half* out_offset = buffers.out + segment.row_offset * out_features;
    std::vector<char> segment_delta;
    char* delta_out = nullptr;
    if (direct_body_encode) {
      append_be64(&body, static_cast<uint64_t>(segment.dtype));
      append_be64(&body, static_cast<uint64_t>(segment.rows));
      append_be64(&body, static_cast<uint64_t>(segment.delta_bytes));
      const size_t delta_start = body.size();
      body.resize(delta_start + segment.delta_bytes);
      delta_out = body.data() + delta_start;
    } else {
      segment_delta.resize(segment.delta_bytes);
      delta_out = segment_delta.data();
    }
    if (segment.dtype == 0) {
      check_cuda(cudaMemcpy(delta_out, out_offset, segment.raw_delta_bytes,
                            cudaMemcpyDeviceToHost),
                 "copy mixed fp16 delta d2h");
    } else if (segment.dtype == 1) {
      const float out_scale = output_scale_from_half(out_offset, output_elems,
                                                     127.0f);
      const float inv_scale = 1.0f / out_scale;
      const int blocks = (output_elems + threads - 1) / threads;
      encode_int8_from_half<<<blocks, threads>>>(
          out_offset, reinterpret_cast<int8_t*>(buffers.encoded), output_elems,
          inv_scale);
      check_cuda(cudaMemcpy(delta_out, buffers.encoded, segment.raw_delta_bytes,
                            cudaMemcpyDeviceToHost),
                 "copy mixed int8 delta d2h");
      std::memcpy(delta_out + segment.raw_delta_bytes, &out_scale,
                  sizeof(float));
    } else {
      const float out_scale = output_scale_from_half(out_offset, output_elems,
                                                     7.0f);
      const float inv_scale = 1.0f / out_scale;
      const int blocks =
          (static_cast<int>(output_packed4) + threads - 1) / threads;
      encode_int4_from_half<<<blocks, threads>>>(
          out_offset, reinterpret_cast<uint8_t*>(buffers.encoded),
          output_elems,
          inv_scale);
      check_cuda(cudaMemcpy(delta_out, buffers.encoded, segment.raw_delta_bytes,
                            cudaMemcpyDeviceToHost),
                 "copy mixed int4 delta d2h");
      std::memcpy(delta_out + segment.raw_delta_bytes, &out_scale,
                  sizeof(float));
    }
    if (!direct_body_encode) {
      append_be64(&body, static_cast<uint64_t>(segment.dtype));
      append_be64(&body, static_cast<uint64_t>(segment.rows));
      append_be64(&body, static_cast<uint64_t>(segment_delta.size()));
      body.insert(body.end(), segment_delta.begin(), segment_delta.end());
    }
  }
  check_cuda(cudaDeviceSynchronize(), "mixed grouped encode sync");
  total.encode_ms = now_ms() - phase_start;
  total.compute_ms = now_ms() - start;
  total.delta_bytes = body.size();
  *delta = std::move(body);
  return total;
}

static std::string make_meta_json(const RunMeta& meta) {
  char buf[768];
  std::snprintf(
      buf, sizeof(buf),
      "{\"backend\":\"%s\",\"compute_ms\":%.6f,\"decode_ms\":%.6f,"
      "\"delta_bytes\":%zu,\"encode_ms\":%.6f,\"fused_xa_ms\":%.6f,"
      "\"gemm_ms\":%.6f,\"b_ms\":%.6f,\"h2d_ms\":%.6f}",
      meta.backend, meta.compute_ms, meta.fused_xa_ms, meta.delta_bytes,
      meta.encode_ms, meta.fused_xa_ms, meta.fused_xa_ms + meta.b_ms,
      meta.b_ms, meta.h2d_ms);
  return std::string(buf);
}

static RunMeta run_coalesced_cuda(std::vector<Buffers>& segment_buffers,
                                  cublasHandle_t handle, const char* payload,
                                  uint64_t payload_size,
                                  std::vector<char>* delta) {
  const double start = now_ms();
  const char* cursor = payload;
  const char* end = payload + payload_size;
  if (payload_size < 8) {
    std::fprintf(stderr, "coalesced payload too small\n");
    std::exit(1);
  }
  const uint64_t segments =
      read_be64(reinterpret_cast<const unsigned char*>(cursor));
  cursor += 8;
  std::vector<CoalescedSegment> parsed;
  parsed.reserve(static_cast<size_t>(segments));
  for (uint64_t i = 0; i < segments; ++i) {
    if (end - cursor < 56) {
      std::fprintf(stderr, "coalesced segment header truncated\n");
      std::exit(1);
    }
    const auto* header = reinterpret_cast<const unsigned char*>(cursor);
    CoalescedSegment segment;
    segment.in_features = static_cast<int>(read_be64(header));
    segment.rank = static_cast<int>(read_be64(header + 8));
    segment.batch = static_cast<int>(read_be64(header + 16));
    segment.block_size = static_cast<int>(read_be64(header + 24));
    segment.dtype = static_cast<int>(read_be64(header + 32));
    segment.out_features = static_cast<int>(read_be64(header + 40));
    segment.bytes = read_be64(header + 48);
    cursor += 56;
    if (segment.in_features <= 0 || segment.out_features <= 0
        || segment.rank <= 0 || segment.batch <= 0
        || segment.block_size <= 0) {
      std::fprintf(stderr, "invalid coalesced segment shape\n");
      std::exit(1);
    }
    const int rows = segment.batch * segment.block_size;
    const size_t expected_bytes =
        activation_bytes_for(rows, segment.in_features, segment.dtype);
    if (segment.bytes != expected_bytes) {
      std::fprintf(stderr,
                   "coalesced segment bytes mismatch: got %llu expected %zu\n",
                   static_cast<unsigned long long>(segment.bytes),
                   expected_bytes);
      std::exit(1);
    }
    if (end - cursor < static_cast<std::ptrdiff_t>(segment.bytes)) {
      std::fprintf(stderr, "coalesced segment payload truncated\n");
      std::exit(1);
    }
    segment.payload = cursor;
    cursor += segment.bytes;
    parsed.push_back(segment);
  }
  if (cursor != end) {
    std::fprintf(stderr, "coalesced payload has trailing bytes\n");
    std::exit(1);
  }

  RunMeta total;
  total.backend = "cuda_coalesced_multi_module_buffer_pool";
  std::vector<char> body;
  append_be64(&body, segments);
  if (segment_buffers.size() < parsed.size()) {
    segment_buffers.resize(parsed.size());
  }
  for (size_t index = 0; index < parsed.size(); ++index) {
    const CoalescedSegment& segment = parsed[index];
    std::vector<char> segment_delta;
    RunMeta meta = run_cuda(segment_buffers[index], handle, segment.payload,
                            segment.in_features, segment.out_features,
                            segment.rank, segment.batch, segment.block_size,
                            segment.dtype, segment.dtype, &segment_delta);
    total.h2d_ms += meta.h2d_ms;
    total.fused_xa_ms += meta.fused_xa_ms;
    total.b_ms += meta.b_ms;
    total.encode_ms += meta.encode_ms;
    append_be64(&body, static_cast<uint64_t>(segment.in_features));
    append_be64(&body, static_cast<uint64_t>(segment.rank));
    append_be64(&body, static_cast<uint64_t>(segment.batch));
    append_be64(&body, static_cast<uint64_t>(segment.block_size));
    append_be64(&body, static_cast<uint64_t>(segment.dtype));
    append_be64(&body, static_cast<uint64_t>(segment.out_features));
    append_be64(&body, static_cast<uint64_t>(segment_delta.size()));
    body.insert(body.end(), segment_delta.begin(), segment_delta.end());
  }
  total.compute_ms = now_ms() - start;
  total.delta_bytes = body.size();
  *delta = std::move(body);
  return total;
}

static bool is_stage_batch_frame(const std::vector<char>& payload) {
  if (payload.size() < kHeaderSize) {
    return false;
  }
  const uint64_t meta_size =
      read_be64(reinterpret_cast<const unsigned char*>(payload.data()));
  const uint64_t body_size =
      read_be64(reinterpret_cast<const unsigned char*>(payload.data() + 8));
  if (meta_size == 0 || kHeaderSize + meta_size + body_size != payload.size()) {
    return false;
  }
  const std::string meta(payload.data() + kHeaderSize,
                         payload.data() + kHeaderSize + meta_size);
  return meta.find("\"request_type\":\"edge_lora_stage_batch_v1\"")
             != std::string::npos
         || meta.find("\"request_type\": \"edge_lora_stage_batch_v1\"")
                != std::string::npos;
}

static RunMeta run_stage_batch_cuda(std::vector<Buffers>& segment_buffers,
                                    cublasHandle_t handle,
                                    const std::vector<char>& frame,
                                    const std::vector<StageWeightEntry>&
                                        stage_weight_entries,
                                    std::vector<char>* response) {
  const double start = now_ms();
  const double parse_start = start;
  const uint64_t meta_size =
      read_be64(reinterpret_cast<const unsigned char*>(frame.data()));
  const uint64_t body_size =
      read_be64(reinterpret_cast<const unsigned char*>(frame.data() + 8));
  const char* meta_start = frame.data() + kHeaderSize;
  const char* body_start = meta_start + meta_size;
  const std::string request_meta(meta_start, meta_start + meta_size);
  const std::string group_id = json_string(request_meta, "group_id");
  const std::string dependency_stage =
      json_string(request_meta, "dependency_stage");
  const uint64_t meta_segment_count =
      json_u64(request_meta, "segment_count");
  const char* cursor = body_start;
  const char* end = body_start + body_size;
  if (end - cursor < 8) {
    throw std::runtime_error("stage-batch body too small");
  }
  const uint64_t body_segment_count =
      read_be64(reinterpret_cast<const unsigned char*>(cursor));
  cursor += 8;
  if (body_segment_count != meta_segment_count) {
    throw std::runtime_error("stage-batch segment count mismatch");
  }

  std::vector<StageBatchSegment> parsed;
  parsed.reserve(static_cast<size_t>(body_segment_count));
  size_t search_pos = request_meta.find("\"segments\"");
  if (search_pos == std::string::npos) {
    throw std::runtime_error("stage-batch request missing segments");
  }
  for (uint64_t i = 0; i < body_segment_count; ++i) {
    if (end - cursor < 8) {
      throw std::runtime_error("stage-batch payload size truncated");
    }
    const uint64_t payload_size =
        read_be64(reinterpret_cast<const unsigned char*>(cursor));
    cursor += 8;
    if (end - cursor < static_cast<std::ptrdiff_t>(payload_size)) {
      throw std::runtime_error("stage-batch payload truncated");
    }
    search_pos = request_meta.find('{', search_pos);
    if (search_pos == std::string::npos) {
      throw std::runtime_error("stage-batch segment metadata missing");
    }
    const size_t object_end = json_object_end(request_meta, search_pos);
    const std::string segment_meta =
        request_meta.substr(search_pos, object_end - search_pos);
    search_pos = object_end;

    StageBatchSegment segment;
    segment.index = static_cast<int>(json_u64(segment_meta, "segment_index"));
    segment.in_features = static_cast<int>(json_u64(segment_meta, "x_width"));
    segment.out_features =
        static_cast<int>(json_u64(segment_meta, "output_width"));
    segment.rank = static_cast<int>(json_u64(segment_meta, "rank"));
    segment.block_size =
        static_cast<int>(json_u64(segment_meta, "block_size"));
    segment.dtype = static_cast<int>(json_u64(segment_meta, "dtype_id"));
    segment.response_dtype = static_cast<int>(json_optional_u64(
        segment_meta, "response_dtype_id", 0, segment.dtype));
    segment.rows = static_cast<int>(json_u64(segment_meta, "row_count"));
    segment.bytes =
        json_u64(segment_meta, "activation_payload_size");
    segment.layer_name = json_string(segment_meta, "layer_name");
    segment.response_slices = json_response_slices(segment_meta);
    segment.payload = cursor;
    if (segment.index != static_cast<int>(i)) {
      throw std::runtime_error("stage-batch segment index mismatch");
    }
    if (segment.block_size <= 0 || segment.rows % segment.block_size != 0) {
      throw std::runtime_error("stage-batch invalid block size");
    }
    if (segment.bytes != payload_size) {
      throw std::runtime_error("stage-batch activation bytes mismatch");
    }
    const size_t expected_bytes =
        activation_bytes_for(segment.rows, segment.in_features, segment.dtype);
    if (segment.bytes != expected_bytes) {
      throw std::runtime_error("stage-batch activation size mismatch");
    }
    parsed.push_back(segment);
    cursor += payload_size;
  }
  if (cursor != end) {
    throw std::runtime_error("stage-batch body has trailing bytes");
  }

  RunMeta total;
  total.backend = "cuda_stage_batch_worker_segment_serial";
  total.parse_ms = now_ms() - parse_start;
  std::vector<std::vector<char>> deltas;
  deltas.reserve(parsed.size());
  if (stage_weight_entries.empty() && segment_buffers.size() < parsed.size()) {
    segment_buffers.resize(parsed.size());
  }
  int real_weight_segments = 0;
  int synthetic_weight_segments = 0;
  const double segment_compute_start = now_ms();
  for (size_t index = 0; index < parsed.size(); ++index) {
    const StageBatchSegment& segment = parsed[index];
    Buffers* segment_buffer = nullptr;
    if (!stage_weight_entries.empty()) {
      const StageWeightEntry* entry =
          find_stage_weight_entry(stage_weight_entries, segment);
      if (entry == nullptr) {
        throw std::runtime_error(
            "stage-batch real-weight manifest missing segment: "
            + segment.layer_name);
      }
      segment_buffer = &stage_weight_buffer_for(segment_buffers, *entry);
    } else {
      segment_buffer = &segment_buffers[index];
    }
    std::vector<char> segment_delta;
    RunMeta meta;
    if (segment.response_slices.empty()) {
      meta = run_cuda(*segment_buffer, handle, segment.payload,
                      segment.in_features, segment.out_features,
                      segment.rank, segment.rows / segment.block_size,
                      segment.block_size, segment.dtype,
                      segment.response_dtype, &segment_delta);
    } else {
      meta = run_cuda_response_slices(
          *segment_buffer, handle, segment.payload, segment.in_features,
          segment.out_features, segment.rank,
          segment.rows / segment.block_size, segment.block_size,
          segment.dtype, segment.response_slices, &segment_delta);
    }
    if (segment_buffer->use_real_weights) {
      ++real_weight_segments;
    } else {
      ++synthetic_weight_segments;
    }
    total.h2d_ms += meta.h2d_ms;
    total.fused_xa_ms += meta.fused_xa_ms;
    total.b_ms += meta.b_ms;
    total.encode_ms += meta.encode_ms;
    total.delta_bytes += segment_delta.size();
    deltas.push_back(std::move(segment_delta));
  }
  total.segment_compute_ms = now_ms() - segment_compute_start;

  const double response_body_start = now_ms();
  std::vector<char> body;
  append_be64(&body, parsed.size());
  std::string segments_json = "[";
  for (size_t i = 0; i < parsed.size(); ++i) {
    if (i) {
      segments_json += ",";
    }
    const StageBatchSegment& segment = parsed[i];
    append_be64(&body, deltas[i].size());
    body.insert(body.end(), deltas[i].begin(), deltas[i].end());
    segments_json += "{";
    segments_json += "\"segment_index\":" + std::to_string(segment.index);
    segments_json += ",\"layer_name\":\"" + json_escape(segment.layer_name)
                     + "\"";
    segments_json += ",\"wire_dtype\":\"";
    if (segment.response_slices.empty()) {
      segments_json += segment.response_dtype == 0
                           ? "fp16"
                           : segment.response_dtype == 1 ? "int8" : "int4";
    } else {
      segments_json += "mixed";
    }
    segments_json += "\"";
    segments_json += ",\"response_wire_dtype\":\"";
    if (segment.response_slices.empty()) {
      segments_json += segment.response_dtype == 0
                           ? "fp16"
                           : segment.response_dtype == 1 ? "int8" : "int4";
    } else {
      segments_json += "mixed";
    }
    segments_json += "\"";
    segments_json += ",\"activation_wire_dtype\":\"";
    segments_json += segment.dtype == 0 ? "fp16" : segment.dtype == 1 ? "int8"
                                                                        : "int4";
    segments_json += "\"";
    segments_json += ",\"dtype_id\":" + std::to_string(segment.response_dtype);
    segments_json += ",\"activation_dtype_id\":"
                     + std::to_string(segment.dtype);
    segments_json += ",\"response_dtype_id\":"
                     + std::to_string(segment.response_dtype);
    if (!segment.response_slices.empty()) {
      segments_json += ",\"response_slices\":[";
      for (size_t slice_index = 0; slice_index < segment.response_slices.size();
           ++slice_index) {
        if (slice_index) {
          segments_json += ",";
        }
        const StageResponseSlice& slice =
            segment.response_slices[slice_index];
        segments_json += "{";
        segments_json += "\"start\":" + std::to_string(slice.start);
        segments_json += ",\"end\":" + std::to_string(slice.end);
        segments_json += ",\"response_dtype_id\":"
                         + std::to_string(slice.dtype);
        segments_json += ",\"response_wire_dtype\":\"";
        segments_json +=
            slice.dtype == 0 ? "fp16" : slice.dtype == 1 ? "int8" : "int4";
        segments_json += "\"}";
      }
      segments_json += "]";
    }
    segments_json += ",\"x_width\":" + std::to_string(segment.in_features);
    segments_json += ",\"output_width\":"
                     + std::to_string(segment.out_features);
    segments_json += ",\"row_count\":" + std::to_string(segment.rows);
    segments_json += ",\"rank\":" + std::to_string(segment.rank);
    segments_json += ",\"block_size\":" + std::to_string(segment.block_size);
    segments_json += ",\"output_shape\":["
                     + std::to_string(segment.rows) + ","
                     + std::to_string(segment.out_features) + "]";
    segments_json += ",\"delta_payload_size\":"
                     + std::to_string(deltas[i].size());
    segments_json += "}";
  }
  segments_json += "]";
  total.response_body_build_ms = now_ms() - response_body_start;
  total.compute_ms = now_ms() - start;
  const std::string meta_json =
      std::string("{\"response_type\":\"edge_lora_stage_batch_v1\",")
      + "\"request_type\":\"edge_lora_stage_batch_v1\","
      + "\"group_id\":\"" + json_escape(group_id) + "\","
      + "\"dependency_stage\":\"" + json_escape(dependency_stage) + "\","
      + "\"segment_count\":" + std::to_string(parsed.size()) + ","
      + "\"total_delta_payload_bytes\":"
      + std::to_string(total.delta_bytes) + ","
      + "\"cache_policy\":\"execute_only_no_activation_cache\","
      + "\"activation_cache_read\":false,"
      + "\"activation_cache_write\":false,"
      + "\"worker_meta\":{\"backend\":\"cuda_stage_batch_worker\","
      + "\"cuda_fused\":false,"
      + "\"segment_serial\":true,"
      + "\"quality_safe\":"
      + (synthetic_weight_segments == 0 && !parsed.empty() ? "true"
                                                           : "false")
      + ","
      + "\"quality_safe_reason\":\""
      + (synthetic_weight_segments == 0 && !parsed.empty()
             ? "all_stage_batch_segments_use_real_weights"
             : "stage_batch_worker_uses_synthetic_segment_weights")
      + "\","
      + "\"real_weight_segments\":" + std::to_string(real_weight_segments)
      + ","
      + "\"synthetic_weight_segments\":"
      + std::to_string(synthetic_weight_segments) + ","
      + "\"real_weight_mode\":\""
      + (stage_weight_entries.empty() ? "stage_batch_segments_unloaded"
                                      : "stage_batch_manifest")
      + "\","
      + "\"compute_ms\":" + std::to_string(total.compute_ms) + ","
      + "\"parse_ms\":" + std::to_string(total.parse_ms) + ","
      + "\"segment_compute_ms\":"
      + std::to_string(total.segment_compute_ms) + ","
      + "\"response_body_build_ms\":"
      + std::to_string(total.response_body_build_ms) + ","
      + "\"segment_count\":" + std::to_string(parsed.size()) + "},"
      + "\"segments\":" + segments_json + "}";
  const double response_pack_start = now_ms();
  response->resize(kHeaderSize + meta_json.size() + body.size());
  write_be64(reinterpret_cast<unsigned char*>(response->data()),
             meta_json.size());
  write_be64(reinterpret_cast<unsigned char*>(response->data() + 8),
             body.size());
  std::memcpy(response->data() + kHeaderSize, meta_json.data(),
              meta_json.size());
  std::memcpy(response->data() + kHeaderSize + meta_json.size(), body.data(),
              body.size());
  total.response_pack_ms = now_ms() - response_pack_start;
  total.compute_ms = now_ms() - start;
  return total;
}

static int listen_socket(const char* host, int port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    std::perror("socket");
    std::exit(1);
  }
  int opt = 1;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  sockaddr_in addr {};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (std::strcmp(host, "0.0.0.0") == 0) {
    addr.sin_addr.s_addr = INADDR_ANY;
  } else if (::inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
    std::fprintf(stderr, "invalid host: %s\n", host);
    std::exit(1);
  }
  if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    std::perror("bind");
    std::exit(1);
  }
  if (::listen(fd, 16) != 0) {
    std::perror("listen");
    std::exit(1);
  }
  return fd;
}

}  // namespace

int main(int argc, char** argv) {
  const char* host = "0.0.0.0";
  const char* weight_a = nullptr;
  const char* weight_b = nullptr;
  const char* stage_weight_manifest = nullptr;
  const char* stage_weight_dir = "";
  int port = 9041;
  int weight_hidden = 0;
  int weight_in = 0;
  int weight_out = 0;
  int weight_rank = 0;
  int max_connections = 1;
  float weight_scaling = 1.0f;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--host") && i + 1 < argc) {
      host = argv[++i];
    } else if (!std::strcmp(argv[i], "--port") && i + 1 < argc) {
      port = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--weight-a") && i + 1 < argc) {
      weight_a = argv[++i];
    } else if (!std::strcmp(argv[i], "--weight-b") && i + 1 < argc) {
      weight_b = argv[++i];
    } else if (!std::strcmp(argv[i], "--stage-weight-manifest")
               && i + 1 < argc) {
      stage_weight_manifest = argv[++i];
    } else if (!std::strcmp(argv[i], "--stage-weight-dir") && i + 1 < argc) {
      stage_weight_dir = argv[++i];
    } else if (!std::strcmp(argv[i], "--weight-hidden") && i + 1 < argc) {
      weight_hidden = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--weight-in") && i + 1 < argc) {
      weight_in = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--weight-out") && i + 1 < argc) {
      weight_out = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--weight-rank") && i + 1 < argc) {
      weight_rank = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--weight-scaling") && i + 1 < argc) {
      weight_scaling = std::atof(argv[++i]);
    } else if (!std::strcmp(argv[i], "--max-connections") && i + 1 < argc) {
      max_connections = std::atoi(argv[++i]);
    }
  }

  cublasHandle_t handle;
  check_cublas(cublasCreate(&handle), "cublas create");
  Buffers buffers;
  std::vector<Buffers> coalesced_buffers;
  std::vector<Buffers> stage_batch_buffers;
  std::vector<StageWeightEntry> stage_weight_entries;
  if (weight_a || weight_b) {
    if (weight_hidden > 0) {
      if (weight_in <= 0) {
        weight_in = weight_hidden;
      }
      if (weight_out <= 0) {
        weight_out = weight_hidden;
      }
    }
    if (!weight_a || !weight_b || weight_in <= 0 || weight_out <= 0
        || weight_rank <= 0) {
      std::fprintf(stderr,
                   "--weight-a/--weight-b require --weight-in/--weight-out "
                   "or --weight-hidden, plus --weight-rank\n");
      std::exit(1);
    }
    buffers.load_real_weights(weight_a, weight_b, weight_in, weight_out,
                              weight_rank, weight_scaling);
  }
  if (stage_weight_manifest) {
    stage_weight_entries = load_stage_weight_manifest(stage_weight_manifest,
                                                      stage_weight_dir);
    if (stage_weight_entries.empty()) {
      std::fprintf(stderr,
                   "stage weight manifest has no usable entries: %s\n",
                   stage_weight_manifest);
      std::exit(1);
    }
    prewarm_stage_weight_buffers(stage_batch_buffers, stage_weight_entries);
  }
  const int server_fd = listen_socket(host, port);
  std::printf(
      "{\"event\":\"listening\",\"backend\":\"cuda\",\"port\":%d,"
      "\"real_weights\":%s,\"stage_weight_entries\":%zu}\n",
      port, buffers.use_real_weights ? "true" : "false",
      stage_weight_entries.size());
  std::fflush(stdout);

  int accepted_connections = 0;
  while (max_connections <= 0 || accepted_connections < max_connections) {
    sockaddr_in peer {};
    socklen_t peer_len = sizeof(peer);
    const int conn = ::accept(server_fd, reinterpret_cast<sockaddr*>(&peer),
                              &peer_len);
    if (conn < 0) {
      std::perror("accept");
      std::exit(1);
    }
    ++accepted_connections;
    int nodelay = 1;
    setsockopt(conn, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    std::printf("{\"event\":\"accepted\",\"connection\":%d}\n",
                accepted_connections);
    std::fflush(stdout);

    while (true) {
      unsigned char header[kHeaderSize];
      const double recv_header_start = now_ms();
      if (!recv_exact(conn, header, sizeof(header))) {
        break;
      }
      const double recv_header_ms = now_ms() - recv_header_start;
      const uint64_t request_id = read_be64(header);
      const uint64_t payload_size = read_be64(header + 8);
      std::vector<char> payload(payload_size);
      const double recv_payload_start = now_ms();
      if (payload_size && !recv_exact(conn, payload.data(), payload_size)) {
        break;
      }
      const double recv_payload_ms = now_ms() - recv_payload_start;
      if (request_id == 0 && payload_size == 0) {
        break;
      }
      if (is_stage_batch_frame(payload)) {
        std::vector<char> response;
        RunMeta stage_meta;
        const double run_start = now_ms();
        try {
          stage_meta = run_stage_batch_cuda(stage_batch_buffers, handle,
                                            payload, stage_weight_entries,
                                            &response);
        } catch (const std::exception& exc) {
          std::fprintf(stderr, "stage-batch request failed: %s\n", exc.what());
          break;
        }
        const double run_ms = now_ms() - run_start;
        unsigned char out_header[kHeaderSize];
        write_be64(out_header, request_id);
        write_be64(out_header + 8, response.size());
        const double send_start = now_ms();
        const bool sent = send_all(conn, out_header, sizeof(out_header)) &&
                          send_all(conn, response.data(), response.size());
        const double send_ms = now_ms() - send_start;
        std::printf(
            "{\"event\":\"stage_batch_request\",\"request_id\":%llu,"
            "\"payload_bytes\":%llu,\"response_bytes\":%zu,"
            "\"recv_header_ms\":%.6f,\"recv_payload_ms\":%.6f,"
            "\"run_ms\":%.6f,\"parse_ms\":%.6f,"
            "\"segment_compute_ms\":%.6f,"
            "\"response_body_build_ms\":%.6f,"
            "\"response_pack_ms\":%.6f,\"send_ms\":%.6f,"
            "\"sent\":%s}\n",
            static_cast<unsigned long long>(request_id),
            static_cast<unsigned long long>(payload_size), response.size(),
            recv_header_ms, recv_payload_ms, run_ms, stage_meta.parse_ms,
            stage_meta.segment_compute_ms,
            stage_meta.response_body_build_ms, stage_meta.response_pack_ms,
            send_ms, sent ? "true" : "false");
        std::fflush(stdout);
        if (!sent) {
          break;
        }
        continue;
      }
      if (payload_size < 40) {
        std::fprintf(stderr, "payload too small\n");
        break;
      }
      const auto* p = reinterpret_cast<const unsigned char*>(payload.data());
      const int in_features = static_cast<int>(read_be64(p));
      const int rank = static_cast<int>(read_be64(p + 8));
      const int batch = static_cast<int>(read_be64(p + 16));
      const int block_size = static_cast<int>(read_be64(p + 24));
      const int dtype_id = static_cast<int>(read_be64(p + 32));
      int out_features = in_features;
      size_t activation_offset = 40;
      if (payload_size >= 48) {
        out_features = static_cast<int>(read_be64(p + 40));
        activation_offset = 48;
      }

      std::vector<char> delta;
      const RunMeta meta =
          dtype_id == 3
              ? run_mixed_cuda_grouped(
                    buffers, handle, payload.data() + activation_offset,
                    in_features, out_features, rank, batch, block_size, true,
                    &delta)
              : dtype_id == 4
                    ? run_mixed_cuda(
                          buffers, handle, payload.data() + activation_offset,
                          in_features, out_features, rank, batch, block_size,
                          &delta)
                    : dtype_id == 5
                          ? run_mixed_cuda_grouped(
                                buffers, handle,
                                payload.data() + activation_offset, in_features,
                                out_features, rank, batch, block_size, false,
                                &delta)
                          : dtype_id == 6
                                ? run_coalesced_cuda(
                                      coalesced_buffers, handle,
                                      payload.data() + activation_offset,
                                      payload_size - activation_offset, &delta)
                                : run_cuda(buffers, handle,
                                           payload.data() + activation_offset,
                                           in_features, out_features, rank,
                                           batch, block_size, dtype_id,
                                           dtype_id, &delta);
      const std::string meta_json = make_meta_json(meta);
      std::vector<char> response(kHeaderSize + meta_json.size() + delta.size());
      write_be64(reinterpret_cast<unsigned char*>(response.data()),
                 meta_json.size());
      write_be64(reinterpret_cast<unsigned char*>(response.data() + 8),
                 delta.size());
      std::memcpy(response.data() + kHeaderSize, meta_json.data(),
                  meta_json.size());
      std::memcpy(response.data() + kHeaderSize + meta_json.size(), delta.data(),
                  delta.size());

      unsigned char out_header[kHeaderSize];
      write_be64(out_header, request_id);
      write_be64(out_header + 8, response.size());
      if (!send_all(conn, out_header, sizeof(out_header)) ||
          !send_all(conn, response.data(), response.size())) {
        break;
      }
    }

    ::close(conn);
    std::printf("{\"event\":\"closed\",\"connection\":%d}\n",
                accepted_connections);
    std::fflush(stdout);
  }

  ::close(server_fd);
  check_cublas(cublasDestroy(handle), "cublas destroy");
  std::printf("{\"event\":\"server_closed\",\"connections\":%d}\n",
              accepted_connections);
  return 0;
}
