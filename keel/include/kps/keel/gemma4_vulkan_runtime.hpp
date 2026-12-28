// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Vulkan Compute Runtime for Gemma-4 Text & Multimodal Ops.
// Designed for discrete AMD RDNA4 GPUs (Vulkan 1.2+, zero .spv blobs in git;
// .comp shaders compile to C++ uint32_t .inc arrays at build time).

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace kps::keel::gemma4_vulkan {

struct VulkanBuffer {
  void* handle{nullptr};       // VkBuffer (cast)
  void* memory{nullptr};       // VkDeviceMemory (cast)
  void* mapped{nullptr};       // non-null when host_visible
  uint64_t size{0};
  uint64_t offset{0};
  bool host_visible{false};
  bool device_local{false};

  [[nodiscard]] bool valid() const noexcept { return handle != nullptr && size > 0; }
};

// Pieces of a copy that a compute batch records into its own command stream.
struct HostPiece {
  const void* src{nullptr};
  uint64_t dst_offset{0};
  uint64_t bytes{0};
};
struct CopyPiece {
  uint64_t src_offset{0};
  uint64_t dst_offset{0};
  uint64_t bytes{0};
};
struct ReadPiece {
  void* dst{nullptr};
  uint64_t src_offset{0};
  uint64_t bytes{0};
};

struct VulkanDeviceInfo {
  std::string device_name;
  uint32_t vendor_id{0};
  uint32_t device_id{0};
  bool is_discrete{false};
  uint64_t total_vram_bytes{0};
  uint64_t active_allocated_bytes{0};
};

enum class GemmDtype : uint32_t {
  BF16 = 0,
  F32 = 1,
  F16 = 2,
  F16Tiles = 3,  // FP16 in 16x16 tiles, laid out by `f16_rows_to_tiles`
};

// FP16 rows [rows, cols] in the order the tiled product reads them; both sizes multiples of 16.
inline void f16_rows_to_tiles(const uint16_t* src, uint32_t rows, uint32_t cols, uint16_t* dst) noexcept {
  for (size_t r = 0u; r < rows; r += 16u) {
    for (size_t c = 0u; c < cols; c += 16u) {
      for (size_t i = 0u; i < 256u; ++i) *dst++ = src[(r + i / 16u) * cols + c + i % 16u];
    }
  }
}

enum class RmsNormMode : uint32_t {
  ScaledF32 = 0,
  Unscaled = 1,
  ScaledBF16 = 2,
};

enum class RopeMode : uint32_t {
  DefaultFull = 0,      // sliding_attention: head_dim=256, theta=10000
  Proportional = 1,     // full_attention: head_dim=512, rotary_dim=128, theta=1e6
  VisionAxial2D = 2,    // vision: H-H-W-W, head_dim=64, spatial_dim=32, theta=100
};

enum class ElementwiseMode : uint32_t {
  GeGLU = 0,
  SiLUMul = 1,
  ScaledResidualAdd = 2,
  Clamp = 3,
};

class Gemma4VulkanRuntime {
 public:
  Gemma4VulkanRuntime();
  ~Gemma4VulkanRuntime();

  Gemma4VulkanRuntime(const Gemma4VulkanRuntime&) = delete;
  Gemma4VulkanRuntime& operator=(const Gemma4VulkanRuntime&) = delete;

  [[nodiscard]] bool init(int device_ordinal, std::string& err);
  void shutdown() noexcept;

  [[nodiscard]] bool is_initialized() const noexcept;
  [[nodiscard]] bool supports_fp16_wmma() const noexcept;
  // The matrix product over 16x16 tiles (`GemmDtype::F16Tiles`): no bias, sizes multiples of 16.
  [[nodiscard]] bool supports_f16_tiles() const noexcept;
  [[nodiscard]] const VulkanDeviceInfo& device_info() const noexcept;
  [[nodiscard]] uint64_t max_vram_budget_bytes() const noexcept;
  void set_max_vram_budget_bytes(uint64_t bytes) noexcept;

  [[nodiscard]] bool alloc_buffer(uint64_t bytes,
                                  bool host_visible,
                                  VulkanBuffer& out,
                                  std::string& err);
  void free_buffer(VulkanBuffer& buf) noexcept;

  [[nodiscard]] bool upload(const VulkanBuffer& dst,
                            const void* src,
                            uint64_t bytes,
                            uint64_t dst_offset,
                            std::string& err);
  [[nodiscard]] bool download(void* dst,
                              const VulkanBuffer& src,
                              uint64_t bytes,
                              uint64_t src_offset,
                              std::string& err);

  // Command batching: callers can group multiple dispatches into a single
  // Vulkan command submission with memory barriers between dependent ops.
  [[nodiscard]] bool begin_batch(std::string& err);
  [[nodiscard]] bool end_and_submit(std::string& err);
  // Drop an open batch without running it; nothing happens when none is open.
  void abandon_batch() noexcept;
  // Room for all that the next batch will upload and read back, so that its host buffers need not
  // grow while the outgrown ones are still held. Outside a batch.
  [[nodiscard]] bool reserve_batch_host(uint64_t up_bytes, uint64_t down_bytes, std::string& err);
  void set_auto_barrier(bool enable) noexcept;
  void emit_barrier() noexcept;
  [[nodiscard]] bool synchronize(std::string& err);

  // Copies inside a batch, in order with its dispatches: no submission and no wait of their own.
  // `batch_upload` takes the host bytes at once; `batch_read` fills its targets when
  // `end_and_submit` returns true, and they must live until then.
  [[nodiscard]] bool batch_upload(const VulkanBuffer& dst, const HostPiece* pieces, size_t n,
                                  std::string& err);
  [[nodiscard]] bool batch_copy(const VulkanBuffer& src, const VulkanBuffer& dst,
                                const CopyPiece* pieces, size_t n, std::string& err);
  [[nodiscard]] bool batch_read(const VulkanBuffer& src, const ReadPiece* pieces, size_t n,
                                std::string& err);

  [[nodiscard]] bool dispatch_gemv_q8(const VulkanBuffer& w_q8,
                                      const VulkanBuffer& x_f32,
                                      const VulkanBuffer* bias_f32,
                                      const VulkanBuffer& y_f32,
                                      uint32_t rows,
                                      uint32_t cols,
                                      uint32_t batch,
                                      uint32_t out_stride,
                                      std::string& err);

  [[nodiscard]] bool dispatch_gemm(const VulkanBuffer& w_buf,
                                   const VulkanBuffer& x_f32,
                                   const VulkanBuffer* bias_f32,
                                   const VulkanBuffer& y_f32,
                                   uint32_t rows,
                                   uint32_t cols,
                                   uint32_t batch,
                                   GemmDtype dtype,
                                   uint32_t out_stride,
                                   std::string& err,
                                   bool same_input = false);
  // `same_input`: x is what the product before this one read, unchanged since. Tiled products then
  // use its tiles again; the others take no notice.

  [[nodiscard]] bool dispatch_rmsnorm(const VulkanBuffer& x_f32,
                                      const VulkanBuffer* w_buf,
                                      const VulkanBuffer& y_f32,
                                      uint32_t rows,
                                      uint32_t cols,
                                      RmsNormMode mode,
                                      float eps,
                                      std::string& err);

  [[nodiscard]] bool dispatch_rope(const VulkanBuffer& qk_f32,
                                   const VulkanBuffer& pos_i32,
                                   uint32_t num_tokens,
                                   uint32_t num_heads,
                                   uint32_t head_dim,
                                   uint32_t rotary_dim,
                                   RopeMode mode,
                                   float theta,
                                   std::string& err);

  [[nodiscard]] bool dispatch_attn(const VulkanBuffer& q_f32,
                                   const VulkanBuffer& k_fp16,
                                   const VulkanBuffer& v_fp16,
                                   const VulkanBuffer& out_f32,
                                   uint32_t n_q_heads,
                                   uint32_t n_kv_heads,
                                   uint32_t head_dim,
                                   uint32_t kv_len,
                                   uint32_t q_pos,
                                   uint32_t q_rows,
                                   uint32_t sliding_window,
                                   uint32_t ring_cap,
                                   float scale,
                                   std::string& err);

  // Attention for several prompts in one KV plane. `kv_span_u32x2` holds, for each of the
  // `q_rows` queries, the first and the last+1 KV position it may read; `kv_len` bounds them all.
  // `dispatch_attn_rows` through matrix instructions, for one kv head and keys and values in tiles.
  // `dispatch_tile_kv` lays FP16 rows [from, from + words) of a kv plane in 16x16 tiles; `from` is a
  // multiple of 16. `width` is the most tiles that any 16 / n_q_heads neighbouring queries read.
  [[nodiscard]] bool supports_attn_tiles(uint32_t n_q_heads, uint32_t n_kv_heads, uint32_t head_dim) const noexcept;
  [[nodiscard]] bool dispatch_tile_kv(const VulkanBuffer& rows_fp16, const VulkanBuffer& tiles, uint32_t head_dim,
                                      uint32_t from, uint32_t words, std::string& err);
  [[nodiscard]] bool dispatch_attn_tiles(const VulkanBuffer& q_f32, const VulkanBuffer& k_tiles,
                                         const VulkanBuffer& v_tiles, const VulkanBuffer& kv_span_u32x2,
                                         const VulkanBuffer& out_f32, uint32_t n_q_heads, uint32_t head_dim,
                                         uint32_t kv_words, uint32_t q_rows, uint32_t width, float scale,
                                         std::string& err);
  [[nodiscard]] bool dispatch_attn_rows(const VulkanBuffer& q_f32,
                                        const VulkanBuffer& k_fp16,
                                        const VulkanBuffer& v_fp16,
                                        const VulkanBuffer& kv_span_u32x2,
                                        const VulkanBuffer& out_f32,
                                        uint32_t n_q_heads,
                                        uint32_t n_kv_heads,
                                        uint32_t head_dim,
                                        uint32_t kv_len,
                                        uint32_t q_rows,
                                        float scale,
                                        std::string& err);

  [[nodiscard]] bool dispatch_attn_shared_prefix(const VulkanBuffer& q_f32,
                                                 const VulkanBuffer& prefix_k_fp16,
                                                 const VulkanBuffer& prefix_v_fp16,
                                                 const VulkanBuffer& tail_k_fp16,
                                                 const VulkanBuffer& tail_v_fp16,
                                                 const VulkanBuffer& meta_uvec4,
                                                 const VulkanBuffer& out_f32,
                                                 uint32_t n_q_heads,
                                                 uint32_t n_kv_heads,
                                                 uint32_t head_dim,
                                                 uint32_t q_rows,
                                                 uint32_t sliding_window,
                                                 uint32_t ring_cap,
                                                 float scale,
                                                 std::string& err);

  [[nodiscard]] bool dispatch_layout_ops(const VulkanBuffer& src_f32,
                                         const VulkanBuffer* idx_u32,
                                         const VulkanBuffer& dst_f32,
                                         uint32_t mode,
                                         uint32_t d0,
                                         uint32_t d1,
                                         uint32_t d2,
                                         uint32_t d3,
                                         uint32_t d4,
                                         uint32_t total_elems,
                                         std::string& err);

  [[nodiscard]] bool dispatch_engram_gate(const VulkanBuffer& h_io_f32,
                                          const VulkanBuffer& k_raw_f32,
                                          const VulkanBuffer& v_raw_f32,
                                          const VulkanBuffer& q_norm_f32,
                                          const VulkanBuffer& k_norm_f32,
                                          uint32_t rows,
                                          uint32_t cols,
                                          float eps,
                                          float inv_sqrt_h,
                                          std::string& err);

  [[nodiscard]] bool dispatch_engram_v3_gate(const VulkanBuffer& h_io_f32,
                                             const VulkanBuffer& k_raw_f32,
                                             const VulkanBuffer& u_ctx_f32,
                                             const VulkanBuffer& q_norm_f32,
                                             const VulkanBuffer& k_norm_f32,
                                             const VulkanBuffer& sconv_dw_f32,
                                             const VulkanBuffer& loop_gamma_f32,
                                             uint32_t rows,
                                             uint32_t cols,
                                             uint32_t lead,
                                             uint32_t k_lead,
                                             uint32_t loop_step,
                                             float eps,
                                             float inv_sqrt_h,
                                             std::string& err);

  [[nodiscard]] bool dispatch_elementwise(const VulkanBuffer& a_f32,
                                          const VulkanBuffer* b_f32,
                                          const VulkanBuffer& out_f32,
                                          uint32_t count,
                                          ElementwiseMode mode,
                                          float p0,
                                          float p1,
                                          std::string& err);

  [[nodiscard]] bool dispatch_kv_write_fp16(const VulkanBuffer& k_f32,
                                            const VulkanBuffer& v_f32,
                                            const VulkanBuffer& k_fp16,
                                            const VulkanBuffer& v_fp16,
                                            uint32_t num_tokens,
                                            uint32_t n_kv_heads,
                                            uint32_t head_dim,
                                            uint32_t pos_start,
                                            uint32_t ring_cap,
                                            std::string& err);

  [[nodiscard]] bool dispatch_vision_attn(const VulkanBuffer& q_f32,
                                          const VulkanBuffer& k_f32,
                                          const VulkanBuffer& v_f32,
                                          const VulkanBuffer& valid_mask_u32,
                                          const VulkanBuffer& out_f32,
                                          uint32_t seq_len,
                                          uint32_t n_heads,
                                          uint32_t head_dim,
                                          float scale,
                                          std::string& err);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace kps::keel::gemma4_vulkan
