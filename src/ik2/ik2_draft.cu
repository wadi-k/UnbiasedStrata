// src/ik2/ik2_draft.cu - maya-ik2's drafter (the design: ik2_draft.hpp).
#include "ik2_draft.hpp"
#include "ik2_kernels.cuh"

#include <cuda_fp16.h>
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>

namespace ik2::draft {
namespace {

namespace k = ik2::k;

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("drafter: ") + what + ": " + cudaGetErrorString(e));
}
void cb(cublasStatus_t e, const char* what) {
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("drafter: ") + what + ": cuBLAS " +
                                                             std::to_string((int) e));
}
template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    cu(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)), "cudaMalloc");
    return p;
}
float bf(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f2bf(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
uint16_t f2h_host(float x) { return __half_as_ushort(__float2half_rn(x)); }
float h2f_host(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// ---- minimal GGUF reader for DSpark drafter checkpoints (Inkling & Caveling layouts)
struct GgufTensor {
    std::vector<int64_t> dims;   // inner-first (GGUF order: ne[0], ne[1], ...)
    uint32_t type = 0;
    uint64_t offset = 0;
    size_t elements() const {
        size_t n = 1;
        for (int64_t d : dims) n *= (size_t) d;
        return n;
    }
};
struct GgufFile {
    std::string path;
    uint64_t data0 = 0;
    std::map<std::string, GgufTensor> t;
};

bool is_gguf_file(const std::string& path) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    char magic[4] = {};
    const bool ok = std::fread(magic, 1, 4, fp) == 4 && std::memcmp(magic, "GGUF", 4) == 0;
    std::fclose(fp);
    return ok;
}

template <class T>
T gguf_read(FILE* fp) {
    T v{};
    if (std::fread(&v, sizeof(T), 1, fp) != 1) throw std::runtime_error("drafter: truncated GGUF");
    return v;
}
std::string gguf_read_str(FILE* fp) {
    const uint64_t n = gguf_read<uint64_t>(fp);
    if (n > (1u << 26)) throw std::runtime_error("drafter: bad GGUF string");
    std::string s(n, '\0');
    if (n && std::fread(&s[0], 1, n, fp) != n) throw std::runtime_error("drafter: truncated GGUF string");
    return s;
}
void gguf_skip_val(FILE* fp, uint32_t ty) {
    static const int kSizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (ty == 8) {
        (void) gguf_read_str(fp);
    } else if (ty == 9) {
        const uint32_t et = gguf_read<uint32_t>(fp);
        const uint64_t len = gguf_read<uint64_t>(fp);
        for (uint64_t i = 0; i < len; ++i) gguf_skip_val(fp, et);
    } else if (ty < 13 && kSizes[ty] > 0) {
        if (_fseeki64(fp, kSizes[ty], SEEK_CUR) != 0) throw std::runtime_error("drafter: GGUF seek failed");
    } else {
        throw std::runtime_error("drafter: unknown GGUF kv type " + std::to_string(ty));
    }
}

GgufFile gguf_open(const std::string& path) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("drafter: cannot open " + path);
    try {
        char magic[4] = {};
        if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0)
            throw std::runtime_error("drafter: not a GGUF file");
        const uint32_t ver = gguf_read<uint32_t>(fp);
        if (ver < 2 || ver > 3) throw std::runtime_error("drafter: unsupported GGUF version " + std::to_string(ver));
        const uint64_t n_tensors = gguf_read<uint64_t>(fp);
        const uint64_t n_kv = gguf_read<uint64_t>(fp);
        uint64_t align = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = gguf_read_str(fp);
            const uint32_t ty = gguf_read<uint32_t>(fp);
            if (key == "general.alignment" && ty == 4) align = gguf_read<uint32_t>(fp);
            else if (key == "general.alignment" && ty == 10) align = gguf_read<uint64_t>(fp);
            else gguf_skip_val(fp, ty);
        }
        GgufFile f;
        f.path = path;
        for (uint64_t i = 0; i < n_tensors; ++i) {
            const std::string name = gguf_read_str(fp);
            const uint32_t nd = gguf_read<uint32_t>(fp);
            GgufTensor gt;
            gt.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) gt.dims[d] = (int64_t) gguf_read<uint64_t>(fp);
            gt.type = gguf_read<uint32_t>(fp);
            gt.offset = gguf_read<uint64_t>(fp);
            f.t[name] = std::move(gt);
        }
        const uint64_t pos = (uint64_t) _ftelli64(fp);
        f.data0 = (pos + align - 1) / align * align;
        std::fclose(fp);
        return f;
    } catch (...) {
        std::fclose(fp);
        throw;
    }
}

std::vector<float> gguf_f32(const GgufFile& f, const std::string& name, size_t expect = 0) {
    auto it = f.t.find(name);
    if (it == f.t.end()) throw std::runtime_error("drafter: no GGUF tensor " + name);
    const GgufTensor& gt = it->second;
    const size_t n = gt.elements();
    if (expect && n != expect)
        throw std::runtime_error("drafter: " + name + " has " + std::to_string(n) + " elems, expected " +
                                 std::to_string(expect));
    size_t nbytes = 0;
    if (gt.type == 0) nbytes = n * 4;
    else if (gt.type == 1 || gt.type == 30) nbytes = n * 2;
    else if (k::block_values((int) gt.type)) nbytes = (n / k::block_values((int) gt.type)) * k::block_bytes((int) gt.type);
    else throw std::runtime_error("drafter: unsupported GGUF type " + std::to_string(gt.type) + " on " + name);
    std::vector<uint8_t> raw(nbytes);
    FILE* fp = std::fopen(f.path.c_str(), "rb");
    if (!fp) throw std::runtime_error("drafter: cannot open " + f.path);
    const bool ok = _fseeki64(fp, (int64_t) (f.data0 + gt.offset), SEEK_SET) == 0 &&
                    std::fread(raw.data(), 1, nbytes, fp) == nbytes;
    std::fclose(fp);
    if (!ok) throw std::runtime_error("drafter: GGUF read failed on " + name);
    std::vector<float> out(n);
    if (gt.type == 0) {
        std::memcpy(out.data(), raw.data(), n * 4);
    } else if (gt.type == 1) {
        const uint16_t* p = (const uint16_t*) raw.data();
        for (size_t i = 0; i < n; ++i) out[i] = h2f_host(p[i]);
    } else if (gt.type == 30) {
        const uint16_t* p = (const uint16_t*) raw.data();
        for (size_t i = 0; i < n; ++i) out[i] = bf(p[i]);
    } else {
        k::decode_host((int) gt.type, raw.data(), n, out.data());
    }
    return out;
}

std::vector<uint16_t> gguf_bf16(const GgufFile& f, const std::string& name, size_t expect = 0) {
    auto it = f.t.find(name);
    if (it == f.t.end()) throw std::runtime_error("drafter: no GGUF tensor " + name);
    const GgufTensor& gt = it->second;
    const size_t n = gt.elements();
    if (expect && n != expect)
        throw std::runtime_error("drafter: " + name + " has " + std::to_string(n) + " elems, expected " +
                                 std::to_string(expect));
    if (gt.type == 30) {
        std::vector<uint16_t> out(n);
        FILE* fp = std::fopen(f.path.c_str(), "rb");
        if (!fp) throw std::runtime_error("drafter: cannot open " + f.path);
        const bool ok = _fseeki64(fp, (int64_t) (f.data0 + gt.offset), SEEK_SET) == 0 &&
                        std::fread(out.data(), 2, n, fp) == n;
        std::fclose(fp);
        if (!ok) throw std::runtime_error("drafter: GGUF read failed on " + name);
        return out;
    }
    const auto fv = gguf_f32(f, name, expect);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = f2bf(fv[i]);
    return out;
}

// ---- safetensors: the header's tensors (name -> dtype, shape, byte range)
struct StTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0, end = 0;
};
struct StFile {
    std::string path;
    uint64_t data0 = 0;
    std::map<std::string, StTensor> t;
};

StFile st_open(const std::string& path) {
    StFile f;
    f.path = path;
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("drafter: cannot open " + path);
    uint64_t n = 0;
    if (std::fread(&n, 8, 1, fp) != 1 || n > (64u << 20)) throw std::runtime_error("drafter: not a safetensors file");
    std::string h(n, '\0');
    if (std::fread(&h[0], 1, n, fp) != n) throw std::runtime_error("drafter: short header");
    std::fclose(fp);
    f.data0 = 8 + n;
    // {"name":{"dtype":"BF16","shape":[a,b],"data_offsets":[x,y]}, ...}: a flat scan is enough for this header
    size_t i = h.find('{') + 1;
    while (true) {
        const size_t q0 = h.find('"', i);
        if (q0 == std::string::npos) break;
        const size_t q1 = h.find('"', q0 + 1);
        const std::string name = h.substr(q0 + 1, q1 - q0 - 1);
        const size_t ob = h.find('{', q1), oe = h.find('}', ob);
        const std::string body = h.substr(ob, oe - ob);
        i = oe + 1;
        if (name == "__metadata__") continue;
        StTensor t;
        const size_t d0 = body.find("\"dtype\"");
        const size_t d1 = body.find('"', body.find(':', d0) + 1), d2 = body.find('"', d1 + 1);
        t.dtype = body.substr(d1 + 1, d2 - d1 - 1);
        auto ints = [&](const char* key) {
            std::vector<int64_t> v;
            const size_t a = body.find(key);
            const size_t b0 = body.find('[', a), b1 = body.find(']', b0);
            const std::string list = body.substr(b0 + 1, b1 - b0 - 1);
            for (const char* p = list.c_str(); *p;) {
                while (*p == ' ' || *p == ',') ++p;
                if (!*p) break;
                v.push_back(std::strtoll(p, (char**) &p, 10));
            }
            return v;
        };
        t.shape = ints("\"shape\"");
        const auto off = ints("\"data_offsets\"");
        if (off.size() != 2) throw std::runtime_error("drafter: bad entry " + name);
        t.begin = (uint64_t) off[0], t.end = (uint64_t) off[1];
        f.t[name] = t;
    }
    return f;
}

std::vector<uint16_t> st_bf16(const StFile& f, const std::string& name, const std::vector<int64_t>& shape) {
    auto it = f.t.find(name);
    if (it == f.t.end()) throw std::runtime_error("drafter: no tensor " + name);
    if (it->second.dtype != "BF16") throw std::runtime_error("drafter: " + name + " is " + it->second.dtype);
    if (it->second.shape != shape) throw std::runtime_error("drafter: " + name + ": unexpected shape");
    const size_t n = (it->second.end - it->second.begin) / 2;
    std::vector<uint16_t> v(n);
#ifdef _WIN32
    FILE* fp = std::fopen(f.path.c_str(), "rb");
    if (!fp) throw std::runtime_error("drafter: cannot open " + f.path);
    if (_fseeki64(fp, (int64_t) (f.data0 + it->second.begin), SEEK_SET) != 0 ||
        std::fread(v.data(), 2, n, fp) != n) {
        std::fclose(fp);
        throw std::runtime_error("drafter: read failed");
    }
    std::fclose(fp);
#else
    const int fd = ::open(f.path.c_str(), O_RDONLY);
    size_t done = 0;
    while (done < n * 2) {
        const ssize_t r = ::pread(fd, (char*) v.data() + done, n * 2 - done, (off_t) (f.data0 + it->second.begin + done));
        if (r <= 0) throw std::runtime_error("drafter: read failed");
        done += (size_t) r;
    }
    ::close(fd);
#endif
    return v;
}

}  // namespace

struct DLayer {
    bool local = false;
    float *in_norm, *post_norm, *dflare, *q_norm, *k_norm, *k_norm_ctx;
    uint16_t *wq, *wk, *wv, *wo, *wkc, *wvc, *wgu, *wd;   // BF16 [out][in]
    float *kc = nullptr, *vc = nullptr;                    // the context caches, F32 [cap][KV * 128] (a window's
    uint16_t *kc16 = nullptr, *vc16 = nullptr;             //  layer) or FP16 (the layer that sees the whole context)
    int cap = 0;                                           // their rows: a ring of the last cap positions
};

struct Drafter {
    int taps = 8, C = 4608, H = 48, KV = 8, F = 18432, R = 256, V = 0, ctx = 0;
    int cap = 0;   // the rows of the layer without a window's context cache (IK2_DRAFT_CTX, default the context)
    float* ctx_tmp = nullptr;   // write_context's K and V rows before an FP16 cache, [2][kMixRows][KV * 128]
    float eps = 1e-6f, theta = 1e6f;
    std::vector<DLayer> L;
    float *alpha, *norm, *mask, *mk_dflare, *rnn_b;
    uint16_t *w1, *rnn_w;
    std::vector<uint16_t> hout_w, hout_b;   // host BF16, for the fold
    bool prefolded = false;                 // Caveling GGUF: markov_w2.weight + markov_w2.bias already pre-folded
    std::vector<uint16_t> prefold_w;        // host FP16 [V][R]
    std::vector<uint16_t> prefold_b;        // host FP16 [V]
    uint16_t *fold_w = nullptr, *fold_b = nullptr;   // FP16 [R][n_rows] (or [n_rows][R] if shortlist), [n_rows]
    int n_rows = 0;
    const int8_t* head_q8 = nullptr;      // the target's head as planar Q8_0 (set_head_q8): the base logits through it
    const uint16_t* head_q8d = nullptr;
    int head_type = -1;                   // raw GGUF blocks head (set_head_raw, e.g. Q5_K)
    const uint8_t* head_raw = nullptr;
    int* shortlist = nullptr;
    float* shortlist_scores = nullptr;
    cublasHandle_t blas;
    cudaStream_t s;
    size_t vram = 0;
    // work
    float *x, *res, *h, *q, *kk, *vv, *o, *gu, *f_rnn, *base, *state, *latent, *proj, *scratch, *mix;
    uint16_t *hb, *hb2, *rnn_in;
    __half* x16;
    int *pos, *ctx_pos, *toks;
    int* h_out = nullptr;   // pinned host [kBlock - 1]
    // CUDA graph capture for propose()
    bool use_graph = true;
    int* h_meta = nullptr;       // pinned host [2]: {P, anchor}
    int* d_meta = nullptr;       // device [2]: {P, anchor}
    float* anchor_buf = nullptr; // device [C] fixed input buffer for graph replay
    struct PGraph {
        int calls = 0;
        const uint16_t* lm_f16 = nullptr;
        int n_rows = 0, n_vocab = 0;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
    } pgraph[kBlock];
};

namespace {

constexpr int kMixRows = 512;
constexpr int kFoldChunk = 4096;

__global__ void iota_kernel(int* out, int start, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = start + i;
}

__global__ void init_block_kernel(const float* anchor_h, const float* mask, float* res, int* pos, int* toks, int T,
                                  int C, int P, int anchor) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t == 0 && blockIdx.x == 0) {
        if (threadIdx.x < T) pos[threadIdx.x] = P + threadIdx.x;
        if (threadIdx.x == 0) toks[0] = anchor;
    }
    if (c < C) res[(size_t) t * C + c] = t == 0 ? anchor_h[c] : mask[(size_t) (t - 1) * C + c];
}

__global__ void init_block_at_kernel(const float* anchor_h, const float* mask, float* res, int* pos, int* toks, int T,
                                     int C, const int* meta) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t == 0 && blockIdx.x == 0) {
        if (threadIdx.x < T) pos[threadIdx.x] = meta[0] + threadIdx.x;
        if (threadIdx.x == 0) toks[0] = meta[1];
    }
    if (c < C) res[(size_t) t * C + c] = t == 0 ? anchor_h[c] : mask[(size_t) (t - 1) * C + c];
}

__global__ void f16_to_f32_kernel(const uint16_t* src, size_t n, float* dst) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(__ushort_as_half(src[i]));
}

__global__ void pack_f16_strided_kernel(const float* src, int m, int n_rows, int r0, uint16_t* dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i < m) dst[(size_t) r * n_rows + r0 + i] = __half_as_ushort(__float2half_rn(src[(size_t) r * m + i]));
}

// Each warp keeps the strongest base candidate among 32 vocabulary entries.
// Only the drafter uses this shortlist; the target still verifies the full vocabulary.
__global__ void draft_shortlist(const float* base, int ld, int vocab, int stride, int* picks) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    float val = token < vocab ? base[(size_t)row * ld + token] : -INFINITY;
    int idx = token;
    for (int step = 16; step; step >>= 1) {
        float v = __shfl_down_sync(0xffffffff, val, step);
        int j = __shfl_down_sync(0xffffffff, idx, step);
        if (v > val || (v == val && j < idx)) val = v, idx = j;
    }
    if (!(threadIdx.x & 31) && token < vocab) picks[row * stride + token / 32] = idx;
}
__global__ void fold_vocab_rows(const float* src, int m, int r0, int R, uint16_t* dst) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * R) {
        const int i = idx / R, r = idx % R;
        dst[(size_t)(r0 + i) * R + r] = __half_as_ushort(__float2half_rn(src[(size_t)r * m + i]));
    }
}
__global__ void shortlist_gemv(const int* ids, int n, const uint16_t* __restrict__ W, const float* __restrict__ x,
                               const float* __restrict__ base, const uint16_t* __restrict__ bias, int R,
                               float* scores) {
    const int lane = threadIdx.x & 31;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (i >= n) return;
    const int token = ids[i];
    const uint16_t* wr = W + (size_t) token * R;
    float dot = 0.0f;
    if ((R & 7) == 0 && (((uintptr_t) wr | (uintptr_t) x) & 15) == 0) {
        const uint4* w8 = (const uint4*) wr;
        const float4* x4 = (const float4*) x;
        const int n8 = R >> 3;
        for (int k = lane; k < n8; k += 32) {
            const uint4 wv = __ldg(w8 + k);
            const float4 xa = __ldg(x4 + 2 * k);
            const float4 xb = __ldg(x4 + 2 * k + 1);
            const __half2 h0 = *reinterpret_cast<const __half2*>(&wv.x);
            const __half2 h1 = *reinterpret_cast<const __half2*>(&wv.y);
            const __half2 h2 = *reinterpret_cast<const __half2*>(&wv.z);
            const __half2 h3 = *reinterpret_cast<const __half2*>(&wv.w);
            const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
            dot += f0.x * xa.x + f0.y * xa.y + f1.x * xa.z + f1.y * xa.w +
                   f2.x * xb.x + f2.y * xb.y + f3.x * xb.z + f3.y * xb.w;
        }
    } else {
        for (int r = lane; r < R; r += 32)
            dot = fmaf(__half2float(__ushort_as_half(__ldg(wr + r))), __ldg(x + r), dot);
    }
    for (int step = 16; step; step >>= 1) dot += __shfl_down_sync(0xffffffff, dot, step);
    if (lane == 0) scores[i] = dot + base[token] + __half2float(__ushort_as_half(bias[token]));
}
__global__ void shortlist_pick(int* out, const int* ids) { *out = ids[*out]; }

uint16_t* up16(Drafter* d, const std::vector<uint16_t>& v) {
    uint16_t* p = dalloc<uint16_t>(v.size());
    cu(cudaMemcpy(p, v.data(), v.size() * 2, cudaMemcpyHostToDevice), "upload");
    d->vram += v.size() * 2;
    return p;
}
float* up32_f(Drafter* d, const std::vector<float>& f) {
    float* p = dalloc<float>(f.size());
    cu(cudaMemcpy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice), "upload");
    d->vram += f.size() * 4;
    return p;
}
float* up32(Drafter* d, const std::vector<uint16_t>& v) {
    std::vector<float> f(v.size());
    for (size_t i = 0; i < v.size(); ++i) f[i] = bf(v[i]);
    return up32_f(d, f);
}

// Y [T][N] (ldy) = X [T][K] BF16 . W [N][K]^T BF16, F32 sums
void gemm_bf(Drafter* d, const uint16_t* W, int N, int K, const uint16_t* X, int T, float* Y, int ldy) {
    const float one = 1.0f, zero = 0.0f;
    cb(cublasGemmEx(d->blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &one, W, CUDA_R_16BF, K, X, CUDA_R_16BF, K, &zero, Y,
                    CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       "gemm_bf");
}
void gemm_h(Drafter* d, const uint16_t* W, int N, int K, const void* X, int T, float* Y, int ldy) {
    const float one = 1.0f, zero = 0.0f;
    cb(cublasGemmEx(d->blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &one, W, CUDA_R_16F, K, X, CUDA_R_16F, K, &zero, Y,
                    CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       "gemm_h");
}

void layer_attn(Drafter* d, DLayer& l, int P, float* out, bool use_dev_pos) {
    const int T = kBlock, HD = d->H * 128, KD = d->KV * 128;
    k::to_bf16(d->h, (size_t) T * d->C, d->hb, d->s);
    gemm_bf(d, l.wq, HD, d->C, d->hb, T, d->q, HD);
    gemm_bf(d, l.wk, KD, d->C, d->hb, T, d->kk, KD);
    gemm_bf(d, l.wv, KD, d->C, d->hb, T, d->vv, KD);
    k::rms(d->q, l.q_norm, T * d->H, 128, d->eps, d->q, d->s);
    k::rms(d->kk, l.k_norm, T * d->KV, 128, d->eps, d->kk, d->s);
    k::rope_neox(d->q, T, d->H, d->pos, d->theta, d->s);
    k::rope_neox(d->kk, T, d->KV, d->pos, d->theta, d->s);
    // Local layers match window=1024 (context [max(0, P - 1023) .. P-1] plus all 8 block tokens).
    if (use_dev_pos) {
        const int window = l.local ? 1023 : l.cap;
        const int S = l.local ? 4 : 16;
        if (l.kc16)
            k::draft_attn_f16_at(d->q, l.kc16, l.vc16, d->d_meta, window, d->kk, d->vv, T, d->H, d->KV, S,
                                 1.0f / std::sqrt(128.0f), d->scratch, d->o, d->s, l.cap);
        else
            k::draft_attn_at(d->q, l.kc, l.vc, d->d_meta, window, d->kk, d->vv, T, d->H, d->KV, S,
                             1.0f / std::sqrt(128.0f), d->scratch, d->o, d->s, l.cap);
    } else {
        const int k_lo = l.local ? std::max(0, P - 1023) : std::max(0, P - l.cap);
        if (l.kc16)
            k::draft_attn_f16(d->q, l.kc16, l.vc16, k_lo, P, d->kk, d->vv, T, d->H, d->KV, 1.0f / std::sqrt(128.0f),
                              d->scratch, d->o, d->s, l.cap);
        else
            k::draft_attn(d->q, l.kc, l.vc, k_lo, P, d->kk, d->vv, T, d->H, d->KV, 1.0f / std::sqrt(128.0f),
                          d->scratch, d->o, d->s, l.cap);
    }
    k::to_bf16(d->o, (size_t) T * HD, d->hb, d->s);
    gemm_bf(d, l.wo, d->C, HD, d->hb, T, out, d->C);
}

void layer_mlp(Drafter* d, DLayer& l, float* out) {
    const int T = kBlock;
    k::to_bf16(d->h, (size_t) T * d->C, d->hb, d->s);
    gemm_bf(d, l.wgu, 2 * d->F, d->C, d->hb, T, d->gu, 2 * d->F);
    k::silu_mul_bf16(d->gu, T, d->F, d->hb2, d->s);
    gemm_bf(d, l.wd, d->C, d->F, d->hb2, T, out, d->C);
}

}  // namespace

const std::vector<int>& tap_layers() {
    static const std::vector<int> v = {5, 11, 17, 23, 29, 35, 41};
    return v;
}

Drafter* load(const std::string& path, int C, int ctx, cublasHandle_t blas, cudaStream_t s) {
    auto* d = new Drafter;
    d->C = C, d->ctx = ctx, d->blas = blas, d->s = s;
    d->use_graph = !(getenv("IK2_DRAFT_GRAPH") && !std::atoi(getenv("IK2_DRAFT_GRAPH")));
    {
        // (IK2_DRAFT_CTX: the positions the layer without a window sees, the last ones; default the whole context)
        const int want = getenv("IK2_DRAFT_CTX") ? std::atoi(getenv("IK2_DRAFT_CTX")) : ctx;
        d->cap = std::min(ctx, std::max(want, 2048));
    }
    const bool mini = C == 2304;
    if (mini) {
        d->H = 24;
        d->F = 9216;
        d->taps = 4;
    } else if (C != 4608) {
        throw std::runtime_error("drafter: unsupported target width");
    }
    const int layers = mini ? 3 : 5;
    const int local_ids[] = {0, 1, 3, 4};

    if (is_gguf_file(path)) {
        const GgufFile f = gguf_open(path);
        const bool mainline = f.t.count("markov_ctx_mix.weight") > 0;
        {
            auto it = f.t.find("markov_w1.weight");
            if (it == f.t.end() || it->second.dims.size() != 2) throw std::runtime_error("drafter: no markov_w1.weight");
            d->R = (int) it->second.dims[0];
            d->V = (int) it->second.dims[1];
        }
        {
            auto it = f.t.find("blk.0.attn_q.weight");
            if (it != f.t.end() && it->second.dims.size() == 2) d->H = (int) (it->second.dims[1] / 128);
            auto itk = f.t.find("blk.0.attn_k.weight");
            if (itk != f.t.end() && itk->second.dims.size() == 2) d->KV = (int) (itk->second.dims[1] / 128);
            auto itf = f.t.find("blk.0.ffn_gate.weight");
            if (itf != f.t.end() && itf->second.dims.size() == 2) d->F = (int) itf->second.dims[1];
        }
        const int64_t H = d->H, KV = d->KV, F = d->F, R = d->R;
        // Context-mix weights: Inkling GGUF stores pre-softmax dspark_fuse.weight; Caveling GGUF stores post-softmax
        // per-layer blk.i.ctx_mix.weight + markov_ctx_mix.weight (already summing to 1.0).
        {
            std::vector<float> a((size_t) (layers + 1) * d->taps);
            if (mainline) {
                for (int r = 0; r < layers; ++r) {
                    const auto v = gguf_f32(f, "blk." + std::to_string(r) + ".ctx_mix.weight", (size_t) d->taps);
                    std::copy(v.begin(), v.end(), a.begin() + (size_t) r * d->taps);
                }
                const auto mv = gguf_f32(f, "markov_ctx_mix.weight", (size_t) d->taps);
                std::copy(mv.begin(), mv.end(), a.begin() + (size_t) layers * d->taps);
            } else {
                const auto fw = gguf_f32(f, "dspark_fuse.weight", (size_t) (layers + 1) * d->taps);
                for (int r = 0; r <= layers; ++r) {
                    float m = -1e30f, sum = 0;
                    for (int t = 0; t < d->taps; ++t) m = std::max(m, fw[(size_t) r * d->taps + t]);
                    for (int t = 0; t < d->taps; ++t)
                        sum += (a[(size_t) r * d->taps + t] = std::exp(fw[(size_t) r * d->taps + t] - m));
                    for (int t = 0; t < d->taps; ++t) a[(size_t) r * d->taps + t] /= sum;
                }
            }
            d->alpha = up32_f(d, a);
        }
        d->L.resize(layers);
        for (int i = 0; i < layers; ++i) {
            DLayer& l = d->L[i];
            const std::string b = "blk." + std::to_string(i) + ".";
            l.local = mini ? i != 1 : std::find(std::begin(local_ids), std::end(local_ids), i) != std::end(local_ids);
            l.in_norm = up32_f(d, gguf_f32(f, b + "attn_norm.weight", (size_t) C));
            l.post_norm = up32_f(d, gguf_f32(f, b + "ffn_norm.weight", (size_t) C));
            l.dflare = up32_f(d, gguf_f32(f, b + (mainline ? "ctx_norm.weight" : "dflare_norm.weight"), (size_t) C));
            l.q_norm = up32_f(d, gguf_f32(f, b + "attn_q_norm.weight", 128));
            l.k_norm = up32_f(d, gguf_f32(f, b + "attn_k_norm.weight", 128));
            l.k_norm_ctx = up32_f(d, gguf_f32(f, b + "attn_k_ctx_norm.weight", 128));
            l.wq = up16(d, gguf_bf16(f, b + "attn_q.weight", (size_t) H * 128 * C));
            l.wk = up16(d, gguf_bf16(f, b + "attn_k.weight", (size_t) KV * 128 * C));
            l.wv = up16(d, gguf_bf16(f, b + "attn_v.weight", (size_t) KV * 128 * C));
            l.wo = up16(d, gguf_bf16(f, b + "attn_output.weight", (size_t) C * H * 128));
            l.wkc = up16(d, gguf_bf16(f, b + "attn_k_ctx.weight", (size_t) KV * 128 * C));
            l.wvc = up16(d, gguf_bf16(f, b + "attn_v_ctx.weight", (size_t) KV * 128 * C));
            {
                auto g = gguf_bf16(f, b + "ffn_gate.weight", (size_t) F * C);
                const auto u = gguf_bf16(f, b + "ffn_up.weight", (size_t) F * C);
                g.insert(g.end(), u.begin(), u.end());
                l.wgu = up16(d, g);
            }
            l.wd = up16(d, gguf_bf16(f, b + "ffn_down.weight", (size_t) C * F));
            if (l.local) {
                l.cap = std::min(ctx, 2048);
                l.kc = dalloc<float>((size_t) l.cap * KV * 128);
                l.vc = dalloc<float>((size_t) l.cap * KV * 128);
                d->vram += (size_t) l.cap * KV * 128 * 8;
            } else {
                l.cap = d->cap;
                l.kc16 = dalloc<uint16_t>((size_t) l.cap * KV * 128);
                l.vc16 = dalloc<uint16_t>((size_t) l.cap * KV * 128);
                d->vram += (size_t) l.cap * KV * 128 * 4;
            }
        }
        d->norm = up32_f(d, gguf_f32(f, "output_norm.weight", (size_t) C));
        {
            const auto mk = gguf_f32(f, "mask_embd.weight");
            std::vector<float> m7((size_t) (kBlock - 1) * C);
            if (mk.size() == (size_t) C) {
                for (int r = 0; r < kBlock - 1; ++r) std::copy(mk.begin(), mk.end(), m7.begin() + (size_t) r * C);
            } else if (mk.size() == (size_t) (kBlock - 1) * C) {
                m7 = mk;
            } else {
                throw std::runtime_error("drafter: unexpected mask_embd.weight size");
            }
            d->mask = up32_f(d, m7);
        }
        d->mk_dflare = up32_f(d, gguf_f32(f, mainline ? "markov_ctx_norm.weight" : "dspark_norm.weight", (size_t) C));
        d->w1 = up16(d, gguf_bf16(f, "markov_w1.weight", (size_t) d->V * R));
        d->rnn_w = up16(d, gguf_bf16(f, "joint_proj.weight", (size_t) 3 * R * (2 * R + 2 * C)));
        d->rnn_b = up32_f(d, gguf_f32(f, "joint_proj.bias", (size_t) 3 * R));
        if (f.t.count("markov_w2.weight")) {
            d->prefolded = true;
            const auto w2f = gguf_f32(f, "markov_w2.weight", (size_t) d->V * R);
            d->prefold_w.resize(w2f.size());
            for (size_t i = 0; i < w2f.size(); ++i) d->prefold_w[i] = f2h_host(w2f[i]);
            const auto b2f = gguf_f32(f, "markov_w2.bias", (size_t) d->V);
            d->prefold_b.resize(b2f.size());
            for (size_t i = 0; i < b2f.size(); ++i) d->prefold_b[i] = f2h_host(b2f[i]);
        } else {
            d->hout_w = gguf_bf16(f, "dspark_hidden_out.weight", (size_t) C * R);
            d->hout_b = gguf_bf16(f, "dspark_hidden_out.bias", (size_t) C);
        }
    } else {
        const StFile f = st_open(path);
        const int64_t H = d->H, KV = d->KV, F = d->F, R = d->R;
        {
            auto it = f.t.find("markov_head.markov_w1.weight");
            if (it == f.t.end() || it->second.shape.size() != 2) throw std::runtime_error("drafter: no markov_w1");
            d->V = (int) it->second.shape[0];
        }
        // fuse_weight [layers+1][taps] -> softmax over each row
        {
            const auto fw = st_bf16(f, "fuse_weight", {layers + 1, d->taps});
            std::vector<float> a(fw.size());
            for (int r = 0; r <= layers; ++r) {
                float m = -1e30f, sum = 0;
                for (int t = 0; t < d->taps; ++t) m = std::max(m, bf(fw[r * d->taps + t]));
                for (int t = 0; t < d->taps; ++t) sum += (a[r * d->taps + t] = std::exp(bf(fw[r * d->taps + t]) - m));
                for (int t = 0; t < d->taps; ++t) a[r * d->taps + t] /= sum;
            }
            d->alpha = up32_f(d, a);
        }
        d->L.resize(layers);
        for (int i = 0; i < layers; ++i) {
            DLayer& l = d->L[i];
            const std::string b = "layers." + std::to_string(i) + ".";
            l.local = mini ? i != 1 : std::find(std::begin(local_ids), std::end(local_ids), i) != std::end(local_ids);
            l.in_norm = up32(d, st_bf16(f, b + "input_layernorm.weight", {C}));
            l.post_norm = up32(d, st_bf16(f, b + "post_attention_layernorm.weight", {C}));
            l.dflare = up32(d, st_bf16(f, b + "dflare_norm.weight", {C}));
            l.q_norm = up32(d, st_bf16(f, b + "self_attn.q_norm.weight", {128}));
            l.k_norm = up32(d, st_bf16(f, b + "self_attn.k_norm.weight", {128}));
            l.k_norm_ctx = up32(d, st_bf16(f, b + "self_attn.k_norm_ctx.weight", {128}));
            l.wq = up16(d, st_bf16(f, b + "self_attn.q_proj.weight", {H * 128, C}));
            l.wk = up16(d, st_bf16(f, b + "self_attn.k_proj.weight", {KV * 128, C}));
            l.wv = up16(d, st_bf16(f, b + "self_attn.v_proj.weight", {KV * 128, C}));
            l.wo = up16(d, st_bf16(f, b + "self_attn.o_proj.weight", {C, H * 128}));
            l.wkc = up16(d, st_bf16(f, b + "self_attn.k_proj_ctx.weight", {KV * 128, C}));
            l.wvc = up16(d, st_bf16(f, b + "self_attn.v_proj_ctx.weight", {KV * 128, C}));
            {
                auto g = st_bf16(f, b + "mlp.gate_proj.weight", {F, C});
                const auto u = st_bf16(f, b + "mlp.up_proj.weight", {F, C});
                g.insert(g.end(), u.begin(), u.end());   // gate's rows, then up's
                l.wgu = up16(d, g);
            }
            l.wd = up16(d, st_bf16(f, b + "mlp.down_proj.weight", {C, F}));
            if (l.local) {   // (a window of 1024: a ring of 2048 rows, F32)
                l.cap = std::min(ctx, 2048);
                l.kc = dalloc<float>((size_t) l.cap * KV * 128);
                l.vc = dalloc<float>((size_t) l.cap * KV * 128);
                d->vram += (size_t) l.cap * KV * 128 * 8;
            } else {         // (the whole context, or IK2_DRAFT_CTX's last positions: FP16)
                l.cap = d->cap;
                l.kc16 = dalloc<uint16_t>((size_t) l.cap * KV * 128);
                l.vc16 = dalloc<uint16_t>((size_t) l.cap * KV * 128);
                d->vram += (size_t) l.cap * KV * 128 * 4;
            }
        }
        d->norm = up32(d, st_bf16(f, "norm.weight", {C}));
        {
            const auto mk1 = st_bf16(f, "mask_embed", {C});
            std::vector<float> m7((size_t) (kBlock - 1) * C);
            for (int r = 0; r < kBlock - 1; ++r)
                for (int c = 0; c < C; ++c) m7[(size_t) r * C + c] = bf(mk1[c]);
            d->mask = up32_f(d, m7);
        }
        d->mk_dflare = up32(d, st_bf16(f, "markov_head.dflare_norm.weight", {C}));
        d->w1 = up16(d, st_bf16(f, "markov_head.markov_w1.weight", {d->V, R}));
        d->rnn_w = up16(d, st_bf16(f, "markov_head.rnn_proj.weight", {3 * R, 2 * R + 2 * C}));
        d->rnn_b = up32(d, st_bf16(f, "markov_head.rnn_proj.bias", {3 * R}));
        d->hout_w = st_bf16(f, "markov_head.hidden_out.weight", {C, R});
        d->hout_b = st_bf16(f, "markov_head.hidden_out.bias", {C});
    }

    // work buffers
    const int64_t H = d->H, KV = d->KV, F = d->F, R = d->R;
    const size_t T = kBlock;
    d->x = dalloc<float>(T * C), d->res = dalloc<float>(T * C), d->h = dalloc<float>(T * C);
    d->q = dalloc<float>(T * H * 128), d->o = dalloc<float>(T * H * 128);
    d->kk = dalloc<float>(std::max<size_t>(T, kMixRows) * KV * 128), d->vv = dalloc<float>(T * KV * 128);
    d->gu = dalloc<float>(T * 2 * F);
    d->hb = dalloc<uint16_t>(std::max<size_t>(T * std::max<int64_t>(C, H * 128), (size_t) kMixRows * C));
    d->hb2 = dalloc<uint16_t>(T * F);
    // (draft_attn's: the logits [H][8][<= cap + T + chunk padding], the chunks' outputs [64][H][8][128], (max, sum))
    d->ctx_tmp = dalloc<float>((size_t) 2 * kMixRows * KV * 128);
    d->scratch = dalloc<float>((size_t) H * 8 * (d->cap + T + 512) + (size_t) 64 * H * 8 * 130);
    d->mix = dalloc<float>((size_t) kMixRows * C);
    d->f_rnn = dalloc<float>(C);
    d->state = dalloc<float>(R), d->latent = dalloc<float>(R), d->proj = dalloc<float>(3 * R);
    d->rnn_in = dalloc<uint16_t>(2 * R + 2 * C);
    d->x16 = dalloc<__half>((kBlock - 1) * (size_t) C);
    d->pos = dalloc<int>(T), d->ctx_pos = dalloc<int>(kMixRows), d->toks = dalloc<int>(kBlock);
    d->d_meta = dalloc<int>(2);
    d->anchor_buf = dalloc<float>(C);
    cu(cudaHostAlloc(&d->h_meta, 2 * sizeof(int), cudaHostAllocDefault), "h_meta");
    cu(cudaHostAlloc(&d->h_out, (kBlock - 1) * sizeof(int), cudaHostAllocDefault), "h_out");
    return d;
}

void fold(Drafter* d, const uint16_t* lm_f16, int n_rows) {
    const int C = d->C, R = d->R;
    d->n_rows = n_rows;
    if (getenv("IK2_DRAFT_SHORTLIST") && atoi(getenv("IK2_DRAFT_SHORTLIST"))) {
        const int stride = (n_rows + 31) / 32;
        d->shortlist = dalloc<int>((kBlock - 1) * stride);
        d->shortlist_scores = dalloc<float>(stride);
    }
    d->fold_w = dalloc<uint16_t>((size_t) R * n_rows);
    d->fold_b = dalloc<uint16_t>(n_rows);
    d->base = dalloc<float>((size_t) (kBlock - 1) * n_rows);
    if (d->prefolded) {
        const int nv = std::min(d->V, n_rows);
        if (d->shortlist) {
            std::vector<uint16_t> w((size_t) n_rows * R, 0);
            std::memcpy(w.data(), d->prefold_w.data(), (size_t) nv * R * 2);
            cu(cudaMemcpy(d->fold_w, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "prefold w");
        } else {
            std::vector<uint16_t> w((size_t) R * n_rows, 0);
            for (int v = 0; v < nv; ++v)
                for (int r = 0; r < R; ++r) w[(size_t) r * n_rows + v] = d->prefold_w[(size_t) v * R + r];
            cu(cudaMemcpy(d->fold_w, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "prefold wT");
        }
        std::vector<uint16_t> b((size_t) n_rows, 0);
        std::memcpy(b.data(), d->prefold_b.data(), (size_t) nv * 2);
        cu(cudaMemcpy(d->fold_b, b.data(), b.size() * 2, cudaMemcpyHostToDevice), "prefold b");
        d->prefold_w.clear(), d->prefold_w.shrink_to_fit();
        d->prefold_b.clear(), d->prefold_b.shrink_to_fit();
        d->vram += ((size_t) R + 1) * n_rows * 2 + (size_t) (kBlock - 1) * n_rows * 4;
        return;
    }
    // fold_w [R][n_rows] = (lm . hidden_out)^T, fold_b [n_rows] = lm . b (stored as FP16 to halve Markov traffic).
    // Compute chunked in F32 (like inkling2_mtp.py's 4096-row double() fold) so BF16 hout_w/b never underflow FP16
    // before the C=4608 inner product, then round once to FP16.
    std::vector<float> ht((size_t) R * C), hb(C);
    for (int c = 0; c < C; ++c)
        for (int r = 0; r < R; ++r) ht[(size_t) r * C + c] = bf(d->hout_w[(size_t) c * R + r]);
    for (int c = 0; c < C; ++c) hb[c] = bf(d->hout_b[c]);
    d->hout_w.clear(), d->hout_w.shrink_to_fit();
    d->hout_b.clear(), d->hout_b.shrink_to_fit();
    float *dht = dalloc<float>(ht.size()), *dhb = dalloc<float>(hb.size());
    cu(cudaMemcpy(dht, ht.data(), ht.size() * sizeof(float), cudaMemcpyHostToDevice), "fold");
    cu(cudaMemcpy(dhb, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice), "fold");
    const int chunk = std::min(kFoldChunk, std::max(1, n_rows));
    float* dlm = dalloc<float>((size_t) chunk * C);
    float* dfw = dalloc<float>((size_t) R * chunk);
    float* dfb = dalloc<float>(chunk);
    const float one = 1.0f, zero = 0.0f;
    for (int r0 = 0; r0 < n_rows; r0 += chunk) {
        const int m = std::min(chunk, n_rows - r0);
        const size_t elems = (size_t) m * C;
        f16_to_f32_kernel<<<(unsigned) ((elems + 255) / 256), 256, 0, d->s>>>(lm_f16 + (size_t) r0 * C, elems, dlm);
        cb(cublasSgemm(d->blas, CUBLAS_OP_T, CUBLAS_OP_N, m, R, C, &one, dlm, C, dht, C, &zero, dfw, m), "fold w");
        cb(cublasSgemv(d->blas, CUBLAS_OP_T, C, m, &one, dlm, C, dhb, 1, &zero, dfb, 1), "fold b");
        if (d->shortlist)
            fold_vocab_rows<<<(m * R + 255) / 256, 256, 0, d->s>>>(dfw, m, r0, R, d->fold_w);
        else
            pack_f16_strided_kernel<<<dim3((unsigned) ((m + 255) / 256), (unsigned) R), 256, 0, d->s>>>(
            dfw, m, n_rows, r0, d->fold_w);
        k::to_f16(dfb, (size_t) m, d->fold_b + r0, d->s);
    }
    cu(cudaStreamSynchronize(d->s), "fold");
    cudaFree(dht), cudaFree(dhb), cudaFree(dlm), cudaFree(dfw), cudaFree(dfb);
    d->vram += ((size_t) R + 1) * n_rows * 2 + (size_t) (kBlock - 1) * n_rows * 4;
}

void write_context(Drafter* d, const float* taps, int ld, int r0, int m, int pos0) {
    const int C = d->C, KD = d->KV * 128;
    for (auto& l : d->L) {
        const int li = (int) (&l - d->L.data());
        for (int a = 0; a < m;) {
            const int at = (pos0 + a) % l.cap;
            const int n = std::min({kMixRows, m - a, l.cap - at});   // (a ring: a chunk ends where it wraps)
            iota_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, d->s>>>(d->ctx_pos, pos0 + a, n);
            k::mix_rms(taps + (size_t) (r0 + a) * C, d->taps, (size_t) ld * C, n, C, d->alpha + li * d->taps, l.dflare,
                       d->eps, d->mix, d->s);
            k::to_bf16(d->mix, (size_t) n * C, d->hb, d->s);
            float* kd = l.kc16 ? d->ctx_tmp : l.kc + (size_t) at * KD;
            float* vd = l.kc16 ? d->ctx_tmp + (size_t) kMixRows * KD : l.vc + (size_t) at * KD;
            gemm_bf(d, l.wkc, KD, C, d->hb, n, kd, KD);
            gemm_bf(d, l.wvc, KD, C, d->hb, n, vd, KD);
            k::rms(kd, l.k_norm_ctx, n * d->KV, 128, d->eps, kd, d->s);
            k::rope_neox(kd, n, d->KV, d->ctx_pos, d->theta, d->s);
            if (l.kc16) {
                k::to_f16(kd, (size_t) n * KD, l.kc16 + (size_t) at * KD, d->s);
                k::to_f16(vd, (size_t) n * KD, l.vc16 + (size_t) at * KD, d->s);
            }
            a += n;
        }
    }
}

void set_f_rnn(Drafter* d, const float* taps, int ld, int row) {
    k::mix_rms(taps + (size_t) row * d->C, d->taps, (size_t) ld * d->C, 1, d->C, d->alpha + d->L.size() * d->taps, d->mk_dflare,
               d->eps, d->f_rnn, d->s);
}

static void propose_launches(Drafter* d, int anchor, const float* anchor_h, int P, const uint16_t* lm_f16, int n_rows,
                             int n_vocab, int proposals, bool use_dev_pos) {
    const int C = d->C, T = kBlock;
    if (use_dev_pos) {
        cu(cudaMemcpyAsync(d->d_meta, d->h_meta, 2 * sizeof(int), cudaMemcpyHostToDevice, d->s), "meta");
        init_block_at_kernel<<<dim3((unsigned) ((C + 255) / 256), (unsigned) T), 256, 0, d->s>>>(
            d->anchor_buf, d->mask, d->res, d->pos, d->toks, T, C, d->d_meta);
    } else {
        init_block_kernel<<<dim3((unsigned) ((C + 255) / 256), (unsigned) T), 256, 0, d->s>>>(
            anchor_h, d->mask, d->res, d->pos, d->toks, T, C, P, anchor);
    }
    const size_t TC = (size_t) T * C;
    // pre-norm layers, the residual carried apart (res = x + res before each norm)
    for (size_t i = 0; i < d->L.size(); ++i) {
        DLayer& l = d->L[i];
        if (i > 0) k::add(d->x, d->res, TC, d->res, d->s);
        k::rms(d->res, l.in_norm, T, C, d->eps, d->h, d->s);
        layer_attn(d, l, P, d->x, use_dev_pos);
        k::add(d->x, d->res, TC, d->res, d->s);
        k::rms(d->res, l.post_norm, T, C, d->eps, d->h, d->s);
        layer_mlp(d, l, d->x);
    }
    k::add(d->x, d->res, TC, d->res, d->s);
    k::rms(d->res, d->norm, T, C, d->eps, d->h, d->s);   // the draft hidden, rows 1 .. 7 used
    // base logits of rows 1 .. 7 through the target's head
    k::to_f16(d->h + C, (size_t) proposals * C, (uint16_t*) d->x16, d->s);
    if (d->head_q8)
        k::q8_tile(d->head_q8, d->head_q8d, n_rows, C, (const uint16_t*) d->x16, proposals, d->base, n_rows, d->s);
    else if (d->head_raw)
        k::mv_blocks_rows(d->head_type, d->head_raw, n_rows, C, (const uint16_t*) d->x16, proposals, d->base, n_rows,
                          d->s);
    else
        gemm_h(d, lm_f16, n_rows, C, d->x16, proposals, d->base, n_rows);
    const int shortlist_n = (n_vocab + 31) / 32;
    if (d->shortlist)
        draft_shortlist<<<dim3((n_vocab + 127) / 128, proposals), 128, 0, d->s>>>(
            d->base, n_rows, n_vocab, shortlist_n, d->shortlist);
    // the Markov head, a token at a time
    cu(cudaMemsetAsync(d->state, 0, d->R * 4, d->s), "state");
    for (int t = 0; t < proposals; ++t) {
        k::rnn_inputs(d->state, d->w1, d->toks + t, d->h + (size_t) (t + 1) * C, d->f_rnn, d->R, C, d->rnn_in, d->s);
        gemm_bf(d, d->rnn_w, 3 * d->R, 2 * d->R + 2 * C, d->rnn_in, 1, d->proj, 3 * d->R);
        k::rnn_gates(d->proj, d->rnn_b, d->R, d->state, d->latent, d->s);
        if (d->shortlist) {
            const int* ids = d->shortlist + t * shortlist_n;
            shortlist_gemv<<<(shortlist_n + 3) / 4, 128, 0, d->s>>>(ids, shortlist_n, d->fold_w, d->latent,
                d->base + (size_t) t * n_rows, d->fold_b, d->R, d->shortlist_scores);
            k::argmax_sum(d->shortlist_scores, nullptr, nullptr, shortlist_n, d->toks + t + 1, d->s);
            shortlist_pick<<<1, 1, 0, d->s>>>(d->toks + t + 1, ids);
        } else {
            k::argmax_gemv_f16(d->fold_w, n_rows, d->latent, d->base + (size_t) t * n_rows, d->fold_b, d->R, n_vocab,
                               d->toks + t + 1, d->s);
        }
    }
    cu(cudaMemcpyAsync(d->h_out, d->toks + 1, proposals * 4, cudaMemcpyDeviceToHost, d->s), "tokens");
}

void propose(Drafter* d, int anchor, const float* anchor_h, int P, const uint16_t* lm_f16, int n_rows, int n_vocab,
             int* out, int proposals) {
    if (d->use_graph && proposals >= 1 && proposals < kBlock) {
        Drafter::PGraph& G = d->pgraph[proposals];
        cu(cudaMemcpyAsync(d->anchor_buf, anchor_h, (size_t) d->C * 4, cudaMemcpyDeviceToDevice, d->s), "anchor");
        d->h_meta[0] = P;
        d->h_meta[1] = anchor;
        const bool same = G.exec && G.lm_f16 == lm_f16 && G.n_rows == n_rows && G.n_vocab == n_vocab;
        if (same) {
            cu(cudaGraphLaunch(G.exec, d->s), "propose graph");
        } else if (G.calls == 0) {
            // Warm up cuBLAS plans/workspaces on first call before graph capture
            propose_launches(d, anchor, anchor_h, P, lm_f16, n_rows, n_vocab, proposals, true);
            G.calls = 1;
        } else {
            if (G.exec) cudaGraphExecDestroy(G.exec), G.exec = nullptr;
            if (G.graph) cudaGraphDestroy(G.graph), G.graph = nullptr;
            cudaError_t ce = cudaStreamBeginCapture(d->s, cudaStreamCaptureModeRelaxed);
            if (ce == cudaSuccess) {
                propose_launches(d, anchor, anchor_h, P, lm_f16, n_rows, n_vocab, proposals, true);
                ce = cudaStreamEndCapture(d->s, &G.graph);
            }
            if (ce == cudaSuccess && G.graph && cudaGraphInstantiate(&G.exec, G.graph, 0) == cudaSuccess) {
                G.lm_f16 = lm_f16, G.n_rows = n_rows, G.n_vocab = n_vocab;
                cu(cudaGraphLaunch(G.exec, d->s), "propose graph");
            } else {
                // Fallback gracefully if graph capture isn't supported on this driver/config
                if (G.graph) cudaGraphDestroy(G.graph), G.graph = nullptr;
                d->use_graph = false;
                propose_launches(d, anchor, anchor_h, P, lm_f16, n_rows, n_vocab, proposals, false);
            }
        }
    } else {
        propose_launches(d, anchor, anchor_h, P, lm_f16, n_rows, n_vocab, proposals, false);
    }
    cu(cudaStreamSynchronize(d->s), "propose");
    std::memcpy(out, d->h_out, proposals * sizeof(int));
}

size_t bytes(const Drafter* d) { return d->vram; }
void set_head_q8(Drafter* d, const int8_t* q8, const uint16_t* q8d) { d->head_q8 = q8, d->head_q8d = q8d; }
void set_head_raw(Drafter* d, int type, const uint8_t* raw) { d->head_type = type, d->head_raw = raw; }

}  // namespace ik2::draft
