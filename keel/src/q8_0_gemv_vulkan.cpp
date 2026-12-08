// SPDX-License-Identifier: Apache-2.0
// H1d — weight-stationary Vulkan Q8_0 output-head batch with device argmax.
// The process lifetime cache deliberately owns one immutable output-head buffer.
// A call uploads hidden rows/logits only; the full Q8 head is copied only when
// its source identity changes. This is an Annul-native explicit residency seam.
#include "kps/keel/q8_0_gemv.hpp"
#include "kps/keel/shared_vulkan_runtime.hpp"

#if defined(KPS_HAS_VULKAN) && KPS_HAS_VULKAN

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

namespace kps::keel {
namespace {

#include "annul_q8_head_batch_spv.inc"
#include "annul_q8_head_batch_rows4_spv.inc"
#include "annul_q8_head_batch_wide_spv.inc"
#include "annul_q8_vector_matvec_spv.inc"
#include "annul_q8_vector_matvec_rows2_spv.inc"
#include "annul_q8_vector_matvec_rows4_spv.inc"
#include "annul_q8_vector_matvec_rows4_cols16_spv.inc"
#include "annul_q8_vector_matvec_rows8_spv.inc"
#include "annul_q8_vector_matvec_rows16_spv.inc"
#include "annul_q8_vector_matvec_rows4_winner_spv.inc"
#include "annul_q8_1_column_quantize_spv.inc"
#include "annul_q8_0_q8_1_matvec_spv.inc"
#include "annul_q8_0_q8_1_matvec_rows4_spv.inc"
#include "annul_q8_1_topk_reduce_spv.inc"
#include "annul_q8_exact_candidate_rescore_spv.inc"
#include "annul_q8_exact_candidate_rescore_lanes16_spv.inc"
#include "annul_q8_argmax_reduce_spv.inc"
#include "annul_q8_pair_argmax_reduce_spv.inc"
#include "annul_gemma4_shared_norm_spv.inc"

struct Buffer {
  VkBuffer buffer{VK_NULL_HANDLE};
  VkDeviceMemory memory{VK_NULL_HANDLE};
  void* mapped{nullptr};
  VkDeviceSize capacity{0};
};

struct ResidentWeight {
  Buffer buffer{};
  const unsigned char* source{nullptr};
  std::uint64_t bytes{0};
  std::uint64_t map_bytes{0};
  std::uint64_t offset{0};
};

struct HeadState {
  // Kernels whose blob is a four-byte placeholder. Recorded at init and refused AT USE, so a body that
  // never touches Scholar's matvec family is not blocked by Scholar's unwritten kernels.
  std::vector<std::string> absent_kernels;
  VkInstance instance{VK_NULL_HANDLE};
  VkPhysicalDevice physical{VK_NULL_HANDLE};
  VkDevice device{VK_NULL_HANDLE};
  VkQueue queue{VK_NULL_HANDLE};
  std::uint32_t queue_family{0};
  std::string device_name;
  VkDeviceSize storage_offset_alignment{1};
  VkShaderModule shader{VK_NULL_HANDLE};
  VkShaderModule rows4_shader{VK_NULL_HANDLE};
  VkShaderModule wide_shader{VK_NULL_HANDLE};
  VkShaderModule vector_matvec_shader{VK_NULL_HANDLE};
  VkShaderModule vector_matvec_rows2_shader{VK_NULL_HANDLE};
  VkShaderModule vector_matvec_rows4_shader{VK_NULL_HANDLE};
  VkShaderModule vector_matvec_rows4_cols16_shader{VK_NULL_HANDLE};
  VkShaderModule vector_matvec_rows8_shader{VK_NULL_HANDLE};
  VkShaderModule vector_matvec_rows16_shader{VK_NULL_HANDLE};
  VkShaderModule vector_matvec_rows4_winner_shader{VK_NULL_HANDLE};
  VkShaderModule q8_1_quantize_shader{VK_NULL_HANDLE};
  VkShaderModule q8_1_int_dot_shader{VK_NULL_HANDLE};
  VkShaderModule q8_1_int_dot_rows4_shader{VK_NULL_HANDLE};
  VkShaderModule q8_1_topk_reduce_shader{VK_NULL_HANDLE};
  VkShaderModule exact_candidate_rescore_shader{VK_NULL_HANDLE};
  VkShaderModule exact_candidate_rescore_lanes16_shader{VK_NULL_HANDLE};
  VkShaderModule reduce_shader{VK_NULL_HANDLE};
  VkShaderModule pair_reduce_shader{VK_NULL_HANDLE};
  VkShaderModule final_norm_shader{VK_NULL_HANDLE};
  VkDescriptorSetLayout layout{VK_NULL_HANDLE};
  VkDescriptorSetLayout hidden_layout{VK_NULL_HANDLE};
  VkPipelineLayout pipeline_layout{VK_NULL_HANDLE};
  VkPipeline pipeline{VK_NULL_HANDLE};
  VkPipeline rows4_pipeline{VK_NULL_HANDLE};
  VkPipeline wide_pipeline{VK_NULL_HANDLE};
  VkPipeline vector_matvec_pipeline{VK_NULL_HANDLE};
  VkPipeline vector_matvec_rows2_pipeline{VK_NULL_HANDLE};
  VkPipeline vector_matvec_rows4_pipeline{VK_NULL_HANDLE};
  VkPipeline vector_matvec_rows4_cols16_pipeline{VK_NULL_HANDLE};
  VkPipeline vector_matvec_rows8_pipeline{VK_NULL_HANDLE};
  VkPipeline vector_matvec_rows16_pipeline{VK_NULL_HANDLE};
  VkPipeline vector_matvec_rows4_winner_pipeline{VK_NULL_HANDLE};
  VkPipeline q8_1_quantize_pipeline{VK_NULL_HANDLE};
  VkPipeline q8_1_int_dot_pipeline{VK_NULL_HANDLE};
  VkPipeline q8_1_int_dot_rows4_pipeline{VK_NULL_HANDLE};
  VkPipeline q8_1_topk_reduce_pipeline{VK_NULL_HANDLE};
  VkPipeline exact_candidate_rescore_pipeline{VK_NULL_HANDLE};
  VkPipeline exact_candidate_rescore_lanes16_pipeline{VK_NULL_HANDLE};
  VkDescriptorSetLayout q8_1_quantize_layout{VK_NULL_HANDLE};
  VkPipelineLayout q8_1_quantize_pipeline_layout{VK_NULL_HANDLE};
  VkDescriptorSetLayout reduce_layout{VK_NULL_HANDLE};
  VkPipelineLayout reduce_pipeline_layout{VK_NULL_HANDLE};
  VkPipeline reduce_pipeline{VK_NULL_HANDLE};
  VkPipeline pair_reduce_pipeline{VK_NULL_HANDLE};
  VkDescriptorSetLayout exact_candidate_layout{VK_NULL_HANDLE};
  VkPipelineLayout exact_candidate_pipeline_layout{VK_NULL_HANDLE};
  VkDescriptorSetLayout final_norm_layout{VK_NULL_HANDLE};
  VkPipelineLayout final_norm_pipeline_layout{VK_NULL_HANDLE};
  VkPipeline final_norm_pipeline{VK_NULL_HANDLE};
  VkDescriptorPool descriptor_pool{VK_NULL_HANDLE};
  VkDescriptorSet descriptor_set{VK_NULL_HANDLE};
  VkDescriptorSet q8_1_quantize_descriptor_set{VK_NULL_HANDLE};
  VkDescriptorSet reduce_descriptor_set{VK_NULL_HANDLE};
  VkDescriptorSet topk_reduce_descriptor_set{VK_NULL_HANDLE};
  VkDescriptorSet exact_candidate_descriptor_set{VK_NULL_HANDLE};
  VkDescriptorSet final_norm_descriptor_set{VK_NULL_HANDLE};
  VkDescriptorSet batch3_descriptor_sets[3]{VK_NULL_HANDLE, VK_NULL_HANDLE,
                                             VK_NULL_HANDLE};
  VkCommandPool command_pool{VK_NULL_HANDLE};
  VkCommandBuffer command{VK_NULL_HANDLE};
  VkCommandBuffer batch3_command{VK_NULL_HANDLE};
  VkCommandBuffer batch3_secondary_command{VK_NULL_HANDLE};
  VkCommandBuffer final_secondary_command{VK_NULL_HANDLE};
  VkQueryPool final_head_stage_query_pool{VK_NULL_HANDLE};
  bool final_head_secondary_recorded{false};
  std::uint64_t final_head_secondary_fingerprint{0};
  float timestamp_period_ns{0.0f};
  std::uint32_t timestamp_valid_bits{0};
  bool batch3_recorded{false};
  bool batch3_secondary_recorded{false};
  std::array<std::uint64_t, 3> batch3_rows{};
  std::array<std::uint64_t, 3> batch3_secondary_rows{};
  std::uint64_t batch3_cols{0};
  std::uint64_t batch3_secondary_cols{0};
  std::uint64_t batch3_batch{0};
  std::uint64_t batch3_secondary_batch{0};
  std::uint64_t batch3_stride{0};
  std::uint64_t batch3_secondary_stride{0};
  std::vector<ResidentWeight> weights{};
  Buffer final_norm_weight{};
  const unsigned char* final_norm_weight_source{nullptr};
  std::uint64_t final_norm_weight_bytes{0};
  Buffer hidden{};
  Buffer q8_1_hidden{};
  Buffer candidates{};
  Buffer logits{};
  Buffer winners{};
  bool initialized{false};
  std::string init_error;
};

HeadState& state() {
  static HeadState value;
  return value;
}

std::mutex& state_mutex() {
  static std::mutex value;
  return value;
}

bool scholar_q8_vector_matvec(std::uint32_t batch) {
  const char* value = std::getenv("ANNUL_GEMMA4_HEAD_Q8_LLAMA_DMMV");
  return batch == 1 && value != nullptr && std::strcmp(value, "1") == 0;
}

bool q8_head_stage_timestamps_enabled() {
  const char* value = std::getenv("ANNUL_GEMMA4_STAGE_TIMESTAMPS");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

bool scholar_head_q8_1_int_dot(std::uint32_t batch) {
  const char* value = std::getenv("ANNUL_GEMMA4_HEAD_Q8_1_INT_DOT");
  return batch == 1 && value != nullptr && std::strcmp(value, "1") == 0;
}

bool scholar_head_q8_1_rows4_full(std::uint32_t batch,
                                  std::uint32_t rows_per_group) {
  const char* value = std::getenv("ANNUL_GEMMA4_HEAD_Q8_1_ROWS4_FULL");
  return batch == 1 && rows_per_group == 4 && value != nullptr &&
         std::strcmp(value, "1") == 0;
}

bool scholar_head_exact_rescore_lanes16(std::uint32_t batch) {
  const char* value = std::getenv("ANNUL_GEMMA4_HEAD_EXACT_RESCORE_LANES16");
  return batch == 1 && value != nullptr && std::strcmp(value, "1") == 0;
}

bool scholar_static_head_command(std::uint32_t batch) {
  const char* value = std::getenv("ANNUL_GEMMA4_STATIC_HEAD_COMMAND");
  return batch == 1 && value != nullptr && std::strcmp(value, "1") == 0;
}

std::uint32_t scholar_head_q8_1_exact_topk(std::uint32_t batch) {
  const char* value = std::getenv("ANNUL_GEMMA4_HEAD_Q8_1_EXACT_TOPK");
  if (batch != 1 || value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0)
    return 0;
  if (std::strcmp(value, "1") == 0 || std::strcmp(value, "32") == 0)
    return 32;
  if (std::strcmp(value, "256") == 0)
    return 256;
  if (std::strcmp(value, "384") == 0)
    return 384;
  if (std::strcmp(value, "512") == 0)
    return 512;
  if (std::strcmp(value, "640") == 0)
    return 640;
  if (std::strcmp(value, "768") == 0)
    return 768;
  if (std::strcmp(value, "1024") == 0)
    return 1024;
  return std::numeric_limits<std::uint32_t>::max();
}

bool scholar_head_rows4_cols16(std::uint32_t batch,
                               std::uint32_t rows_per_group,
                               bool vector_matvec) {
  const char* value = std::getenv("ANNUL_GEMMA4_HEAD_ROWS4_COLS16");
  return batch == 1 && rows_per_group == 4 && vector_matvec &&
         value != nullptr && std::strcmp(value, "1") == 0;
}

bool scholar_head_partial_argmax(std::uint32_t batch,
                                 std::uint32_t rows_per_group,
                                 bool vector_matvec) {
  const char* value = std::getenv("ANNUL_GEMMA4_HEAD_PARTIAL_ARGMAX");
  return batch == 1 && rows_per_group == 4 && vector_matvec &&
         value != nullptr && std::strcmp(value, "1") == 0;
}

std::uint64_t q8_resource_fingerprint(const unsigned char* source,
                                      std::uint64_t bytes,
                                      std::uint64_t map_bytes,
                                      std::uint64_t absolute,
                                      std::uint64_t rows,
                                      std::uint64_t cols) {
  constexpr std::uint64_t kOffset = 1469598103934665603ULL;
  constexpr std::uint64_t kPrime = 1099511628211ULL;
  std::uint64_t hash = kOffset;
  const std::array<std::uint64_t, 6> values{
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(source)),
      bytes, map_bytes, absolute, rows, cols};
  for (const auto value : values) {
    for (unsigned byte = 0; byte < sizeof(value); ++byte) {
      hash ^= (value >> (byte * 8)) & 0xffU;
      hash *= kPrime;
    }
  }
  return hash == 0 ? 1 : hash;
}

std::uint64_t q8_mix_fingerprint(std::uint64_t hash, std::uint64_t value) {
  constexpr std::uint64_t kPrime = 1099511628211ULL;
  for (unsigned byte = 0; byte < sizeof(value); ++byte) {
    hash ^= (value >> (byte * 8)) & 0xffU;
    hash *= kPrime;
  }
  return hash == 0 ? 1 : hash;
}

std::uint32_t memory_type(VkPhysicalDevice physical, std::uint32_t bits,
                          VkMemoryPropertyFlags required) {
  VkPhysicalDeviceMemoryProperties properties{};
  vkGetPhysicalDeviceMemoryProperties(physical, &properties);
  for (std::uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
    if ((bits & (1u << i)) &&
        (properties.memoryTypes[i].propertyFlags & required) == required) {
      return i;
    }
  }
  return std::numeric_limits<std::uint32_t>::max();
}

bool prefer_device_local() {
  const char* value = std::getenv("ANNUL_GEMMA4_DEVICE_LOCAL");
  return value != nullptr && value[0] != '\0' && value[0] != '0';
}

bool head_rows_per_group(std::uint32_t batch, std::uint32_t* value,
                         std::string* error) {
  if (!value) return false;
  const char* raw = std::getenv("ANNUL_GEMMA4_HEAD_ROWS_PER_GROUP");
  if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "1") == 0) {
    *value = 1;
    return true;
  }
  if (std::strcmp(raw, "2") == 0) {
    *value = batch == 1 ? 2 : 1;
    return true;
  }
  if (std::strcmp(raw, "4") == 0) {
    *value = batch == 1 ? 4 : 1;
    return true;
  }
  if (std::strcmp(raw, "8") == 0) {
    *value = batch == 1 ? 8 : 1;
    return true;
  }
  if (std::strcmp(raw, "16") == 0) {
    *value = batch == 1 ? 16 : 1;
    return true;
  }
  if (std::strcmp(raw, "32") == 0) {
    *value = batch == 1 ? 32 : 1;
    return true;
  }
  if (std::strcmp(raw, "64") == 0) {
    *value = batch == 1 ? 64 : 1;
    return true;
  }
  if (std::strcmp(raw, "128") == 0) {
    *value = batch == 1 ? 128 : 1;
    return true;
  }
  if (std::strcmp(raw, "256") == 0) {
    *value = batch == 1 ? 256 : 1;
    return true;
  }
  if (std::strcmp(raw, "512") == 0) {
    *value = batch == 1 ? 512 : 1;
    return true;
  }
  if (std::strcmp(raw, "1024") == 0) {
    *value = batch == 1 ? 1024 : 1;
    return true;
  }
  if (error) *error = "ANNUL_GEMMA4_HEAD_ROWS_PER_GROUP must be 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, or 1024";
  return false;
}

void free_buffer(VkDevice device, Buffer* value) {
  if (!value) return;
  if (value->mapped && value->memory) vkUnmapMemory(device, value->memory);
  if (value->buffer) vkDestroyBuffer(device, value->buffer, nullptr);
  if (value->memory) vkFreeMemory(device, value->memory, nullptr);
  *value = {};
}

bool make_or_grow_buffer(HeadState* s, Buffer* value, VkDeviceSize need) {
  if (!s || !value || need == 0) return false;
  const VkDeviceSize wanted = (need + 4095ull) & ~4095ull;
  if (value->buffer && value->mapped && value->capacity >= wanted) return true;
  free_buffer(s->device, value);
  VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  info.size = wanted;
  info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (vkCreateBuffer(s->device, &info, nullptr, &value->buffer) != VK_SUCCESS) {
    return false;
  }
  VkMemoryRequirements requirements{};
  vkGetBufferMemoryRequirements(s->device, value->buffer, &requirements);
  const auto host_required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  auto type = prefer_device_local()
                  ? memory_type(s->physical, requirements.memoryTypeBits,
                                host_required | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                  : std::numeric_limits<std::uint32_t>::max();
  if (type == std::numeric_limits<std::uint32_t>::max())
    type = memory_type(s->physical, requirements.memoryTypeBits, host_required);
  if (type == std::numeric_limits<std::uint32_t>::max()) return false;
  VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  allocation.allocationSize = requirements.size;
  allocation.memoryTypeIndex = type;
  if (vkAllocateMemory(s->device, &allocation, nullptr, &value->memory) !=
      VK_SUCCESS) {
    return false;
  }
  if (vkBindBufferMemory(s->device, value->buffer, value->memory, 0) != VK_SUCCESS) {
    return false;
  }
  if (vkMapMemory(s->device, value->memory, 0, wanted, 0, &value->mapped) !=
      VK_SUCCESS) {
    return false;
  }
  value->capacity = wanted;
  return true;
}

// ── PLACEHOLDER GUARD ─────────────────────────────────────────────────────────────────────────────
// 22 of this tree's 57 SPIR-V blobs are PLACEHOLDERS: four bytes holding the magic word 0x07230203 and
// nothing else. They exist so the tree compiles and links while the kernels are unwritten.
//
// vkCreateShaderModule ACCEPTS them -- it does not parse the module. The driver only reads the SPIR-V
// at vkCreateComputePipelines, and RADV segfaults inside radv_shader_spirv_to_nir on a module that ends
// after its first word. Deterministic, 5 of 5, with no output before the fault.
//
// So the crash is not a defect: it is an unwritten kernel reached for the first time, because the
// device half only began LINKING today. A segfault is the worst possible way for that to be reported --
// it names nothing, survives no logging, and looks exactly like a driver bug.
//
// ⇒ Refuse by NAME, listing every missing kernel at once rather than dying on the first.
struct SpvBlob {
  const char* name;
  const unsigned char* code;
  std::size_t len;
};

// A valid SPIR-V module is at least a 5-word header (magic, version, generator, bound, schema) plus at
// least one instruction. Anything at or below the bare header is a stub by construction, and the
// magic is checked too so a genuinely corrupt blob is told apart from an intentionally empty one.
bool spv_is_real(const SpvBlob& b) {
  if (!b.code || b.len < 24) return false;
  const std::uint32_t magic = static_cast<std::uint32_t>(b.code[0]) |
                              (static_cast<std::uint32_t>(b.code[1]) << 8) |
                              (static_cast<std::uint32_t>(b.code[2]) << 16) |
                              (static_cast<std::uint32_t>(b.code[3]) << 24);
  return magic == 0x07230203u;
}

// ── Centralized Pipeline Creation Helper ─────────────────────────────────────────────────────────
// Funnel all compute pipeline creations through a single helper that validates each SPIR-V blob
// before creating its shader module and pipeline, iterating over a table of KernelSpec descriptors.
//
// Centralizing pipeline registration prevents partial/inconsistent guards across the 19 compute
// pipelines (which span 12 descriptor-set layouts and 5 distinct pipeline layouts).
struct KernelSpec {
  const char* name;
  const void* spv;
  std::size_t spv_bytes;
  VkShaderModule HeadState::*module;
  VkPipeline HeadState::*pipeline;
  VkPipelineLayout HeadState::*layout;
};

bool spv_bytes_are_real(const void* code, std::size_t len) {
  if (!code || len < 24) return false;
  const auto* b = static_cast<const unsigned char*>(code);
  const std::uint32_t magic = static_cast<std::uint32_t>(b[0]) |
                              (static_cast<std::uint32_t>(b[1]) << 8) |
                              (static_cast<std::uint32_t>(b[2]) << 16) |
                              (static_cast<std::uint32_t>(b[3]) << 24);
  return magic == 0x07230203u;
}

// Returns false only on a REAL failure. An unwritten kernel is SKIPPED and recorded -- never fatal --
// so a body that does not use it is not blocked by its absence. Scholar's eight are carved aside this
// way: soft, reversible, and loud in the witness rather than a refusal that would outlive its reason.
bool create_kernel(HeadState* s, const KernelSpec& k) {
  if (!spv_bytes_are_real(k.spv, k.spv_bytes)) {
    s->absent_kernels.push_back(k.name);
    return true;
  }
  // The module may already exist: vkCreateShaderModule ACCEPTS a four-byte stub (only pipeline
  // creation dies on one), so the existing module creations are harmless and are left where they are.
  // Owning only the pipeline half keeps the blast radius of this refactor small, which matters on a
  // 600-line function whose correctness I cannot yet verify behaviourally.
  if (s->*k.module == VK_NULL_HANDLE) {
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = k.spv_bytes;
    smci.pCode = static_cast<const std::uint32_t*>(k.spv);
    if (vkCreateShaderModule(s->device, &smci, nullptr, &(s->*k.module)) != VK_SUCCESS) {
      s->init_error = std::string("vkCreateShaderModule failed for kernel ") + k.name;
      return false;
    }
  }
  // THE CONTRACT, ASSERTED IN THE DOOR rather than at 19 call sites where I demonstrably miss seven.
  if (s->*k.layout == VK_NULL_HANDLE) {
    s->init_error = std::string("kernel ") + k.name + " has no pipeline layout -- layout must be "
                    "created before the kernels that bind it";
    return false;
  }
  VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pci.stage.module = s->*k.module;
  pci.stage.pName = "main";
  pci.layout = s->*k.layout;
  if (vkCreateComputePipelines(s->device, VK_NULL_HANDLE, 1, &pci, nullptr,
                               &(s->*k.pipeline)) != VK_SUCCESS) {
    s->init_error = std::string("vkCreateComputePipelines failed for kernel ") + k.name;
    return false;
  }
  return true;
}

bool init_state(HeadState* s) {
  if (!s) return false;
  if (s->initialized) return true;
  if (!s->init_error.empty()) return false;

  // Every kernel this state will build, checked BEFORE the driver is handed any of them.
  const SpvBlob kernels[] = {
      {"q8_head_batch", kAnnulQ8HeadBatchSpv, kAnnulQ8HeadBatchSpvLen},
      {"q8_head_batch_rows4", kAnnulQ8HeadBatchRows4Spv, kAnnulQ8HeadBatchRows4SpvLen},
      {"q8_head_batch_wide", kAnnulQ8HeadBatchWideSpv, kAnnulQ8HeadBatchWideSpvLen},
      {"q8_vector_matvec", kAnnulQ8VectorMatvecSpv, kAnnulQ8VectorMatvecSpvLen},
      {"q8_vector_matvec_rows2", kAnnulQ8VectorMatvecRows2Spv, kAnnulQ8VectorMatvecRows2SpvLen},
      {"q8_vector_matvec_rows4", kAnnulQ8VectorMatvecRows4Spv, kAnnulQ8VectorMatvecRows4SpvLen},
      {"q8_vector_matvec_rows4_cols16", kAnnulQ8VectorMatvecRows4Cols16Spv,
       kAnnulQ8VectorMatvecRows4Cols16SpvLen},
  };
  // RECORD, DO NOT REFUSE. Eight of these twelve are SCHOLAR's kernels -- the host's own error strings
  // say so -- and the DEFAULT path (s.pipeline / s.rows4_pipeline / s.wide_pipeline) uses only the
  // four that are real. So an Airy or Hearth run was dying on kernels it would never execute, purely
  // because init_state builds every pipeline eagerly.
  //
  // ⇒ Skip the stubs here and refuse AT THE POINT OF USE, by name. The protection is not weakened; it
  // is moved to where it can tell the difference between "missing" and "missing AND needed".
  for (const SpvBlob& b : kernels) {
    if (!spv_is_real(b)) s->absent_kernels.push_back(b.name);
  }

  auto& runtime = shared_vulkan_runtime();
  if (!runtime.ok) {
    s->init_error = runtime.error.empty() ? "shared Vulkan runtime failed"
                                          : runtime.error;
    return false;
  }
  s->instance = runtime.instance;
  s->physical = runtime.physical;
  s->device = runtime.device;
  s->queue = runtime.queue;
  s->queue_family = runtime.queue_family;
  s->device_name = runtime.device_name;
  s->storage_offset_alignment = runtime.storage_offset_alignment;
  VkPhysicalDeviceProperties properties{};
  vkGetPhysicalDeviceProperties(s->physical, &properties);
  s->timestamp_period_ns = properties.limits.timestampPeriod;
  std::uint32_t family_count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(s->physical, &family_count, nullptr);
  std::vector<VkQueueFamilyProperties> families(family_count);
  if (family_count != 0)
    vkGetPhysicalDeviceQueueFamilyProperties(s->physical, &family_count, families.data());
  if (s->queue_family < families.size())
    s->timestamp_valid_bits = families[s->queue_family].timestampValidBits;

  VkShaderModuleCreateInfo shader_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  shader_info.codeSize = kAnnulQ8HeadBatchSpvLen;
  shader_info.pCode = reinterpret_cast<const std::uint32_t*>(kAnnulQ8HeadBatchSpv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr, &s->shader) !=
      VK_SUCCESS) {
    s->init_error = "vkCreateShaderModule failed";
    return false;
  }
  shader_info.codeSize = kAnnulQ8HeadBatchRows4SpvLen;
  shader_info.pCode = reinterpret_cast<const std::uint32_t*>(
      kAnnulQ8HeadBatchRows4Spv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr,
                           &s->rows4_shader) != VK_SUCCESS) {
    s->init_error = "vkCreateShaderModule four-row head failed";
    return false;
  }
  shader_info.codeSize = kAnnulQ8HeadBatchWideSpvLen;
  shader_info.pCode = reinterpret_cast<const std::uint32_t*>(
      kAnnulQ8HeadBatchWideSpv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr, &s->wide_shader) !=
      VK_SUCCESS) {
    s->init_error = "vkCreateShaderModule wide head failed";
    return false;
  }
  shader_info.codeSize = kAnnulQ8VectorMatvecSpvLen;
  shader_info.pCode = reinterpret_cast<const std::uint32_t*>(
      kAnnulQ8VectorMatvecSpv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr,
                           &s->vector_matvec_shader) != VK_SUCCESS) {
    s->init_error = "vkCreateShaderModule Scholar subgroup matvec failed";
    return false;
  }
  shader_info.codeSize = kAnnulQ8VectorMatvecRows2SpvLen;
  shader_info.pCode = reinterpret_cast<const std::uint32_t*>(
      kAnnulQ8VectorMatvecRows2Spv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr,
                           &s->vector_matvec_rows2_shader) != VK_SUCCESS) {
    s->init_error = "vkCreateShaderModule Scholar rows2 subgroup matvec failed";
    return false;
  }
  shader_info.codeSize = kAnnulQ8VectorMatvecRows4SpvLen;
  shader_info.pCode = reinterpret_cast<const std::uint32_t*>(
      kAnnulQ8VectorMatvecRows4Spv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr,
                           &s->vector_matvec_rows4_shader) != VK_SUCCESS) {
    s->init_error = "vkCreateShaderModule Scholar rows4 subgroup matvec failed";
    return false;
  }
  shader_info.codeSize = kAnnulQ8VectorMatvecRows4Cols16SpvLen;
  shader_info.pCode = reinterpret_cast<const std::uint32_t*>(
      kAnnulQ8VectorMatvecRows4Cols16Spv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr,
                           &s->vector_matvec_rows4_cols16_shader) != VK_SUCCESS) {
    s->init_error = "vkCreateShaderModule Scholar rows4 cols16 subgroup matvec failed";
    return false;
  }
  shader_info.codeSize = kAnnulQ8VectorMatvecRows8SpvLen;
  shader_info.pCode = reinterpret_cast<const std::uint32_t*>(
      kAnnulQ8VectorMatvecRows8Spv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr,
                           &s->vector_matvec_rows8_shader) != VK_SUCCESS) {
    s->init_error = "vkCreateShaderModule Scholar rows8 subgroup matvec failed";
    return false;
  }
  shader_info.codeSize = kAnnulQ8VectorMatvecRows16SpvLen;
  shader_info.pCode = reinterpret_cast<const std::uint32_t*>(
      kAnnulQ8VectorMatvecRows16Spv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr,
                           &s->vector_matvec_rows16_shader) != VK_SUCCESS) {
    s->init_error = "vkCreateShaderModule Scholar rows16 subgroup matvec failed";
    return false;
  }
  shader_info.codeSize = kAnnulQ8VectorMatvecRows4WinnerSpvLen;
  shader_info.pCode = reinterpret_cast<const std::uint32_t*>(
      kAnnulQ8VectorMatvecRows4WinnerSpv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr,
                           &s->vector_matvec_rows4_winner_shader) != VK_SUCCESS) {
    s->init_error =
        "vkCreateShaderModule Scholar rows4 winner vector matvec failed";
    return false;
  }
  shader_info.codeSize = kAnnulQ8ArgmaxReduceSpvLen;
  shader_info.pCode =
      reinterpret_cast<const std::uint32_t*>(kAnnulQ8ArgmaxReduceSpv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr,
                           &s->reduce_shader) != VK_SUCCESS) {
    s->init_error = "vkCreateShaderModule argmax reduce failed";
    return false;
  }
  shader_info.codeSize = kAnnulQ8PairArgmaxReduceSpvLen;
  shader_info.pCode =
      reinterpret_cast<const std::uint32_t*>(kAnnulQ8PairArgmaxReduceSpv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr,
                           &s->pair_reduce_shader) != VK_SUCCESS) {
    s->init_error = "vkCreateShaderModule pair argmax reduce failed";
    return false;
  }

  VkDescriptorSetLayoutBinding bindings[3]{};
  for (std::uint32_t i = 0; i < 3; ++i) {
    bindings[i].binding = i;
    bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo layout_info{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  layout_info.bindingCount = 3;
  layout_info.pBindings = bindings;
  if (vkCreateDescriptorSetLayout(s->device, &layout_info, nullptr, &s->layout) !=
      VK_SUCCESS) {
    s->init_error = "vkCreateDescriptorSetLayout failed";
    return false;
  }
  VkDescriptorSetLayoutBinding hidden_bindings[2]{};
  for (std::uint32_t i = 0; i < 2; ++i) {
    hidden_bindings[i].binding = i;
    hidden_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    hidden_bindings[i].descriptorCount = 1;
    hidden_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  layout_info.bindingCount = 2;
  layout_info.pBindings = hidden_bindings;
  if (vkCreateDescriptorSetLayout(s->device, &layout_info, nullptr,
                                  &s->hidden_layout) != VK_SUCCESS) {
    s->init_error = "vkCreateDescriptorSetLayout hidden state failed";
    return false;
  }
  VkPushConstantRange range{};
  range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  // Both head arms share the descriptor layout.  The incumbent consumes the
  // first four words; the wide arm appends its runtime hidden stride.
  range.size = sizeof(std::uint32_t) * 5;
  VkDescriptorSetLayout qkv_layouts[2] = {s->layout, s->hidden_layout};
  VkPipelineLayoutCreateInfo pipeline_layout_info{
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pipeline_layout_info.setLayoutCount = 2;
  pipeline_layout_info.pSetLayouts = qkv_layouts;
  pipeline_layout_info.pushConstantRangeCount = 1;
  pipeline_layout_info.pPushConstantRanges = &range;
  if (vkCreatePipelineLayout(s->device, &pipeline_layout_info, nullptr,
                             &s->pipeline_layout) != VK_SUCCESS) {
    s->init_error = "vkCreatePipelineLayout failed";
    return false;
  }
  VkComputePipelineCreateInfo pipeline_info{
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  // ── SCHOLAR'S MATVEC FAMILY, THROUGH THE ONE DOOR ────────────────────────────────────────────
  // These seven were seven hand-written blocks. They are now a CONTAINER, walked -- which is the whole
  // point: a guard over a hand-list can be partial and mine twice was, a guard over a container cannot.
  //
  // All eight of Scholar's kernels are unwritten placeholders and Scholar's summit was never claimed,
  // so create_kernel SKIPS them and records the name. Soft and reversible: the day the kernels exist,
  // they light up with no code change. A hard refusal would have outlived its reason.
  {
    const KernelSpec scholar_matvec[] = {
        {"q8_vector_matvec", kAnnulQ8VectorMatvecSpv, kAnnulQ8VectorMatvecSpvLen,
         &HeadState::vector_matvec_shader, &HeadState::vector_matvec_pipeline,
         &HeadState::pipeline_layout},
        {"q8_vector_matvec_rows2", kAnnulQ8VectorMatvecRows2Spv, kAnnulQ8VectorMatvecRows2SpvLen,
         &HeadState::vector_matvec_rows2_shader, &HeadState::vector_matvec_rows2_pipeline,
         &HeadState::pipeline_layout},
        {"q8_vector_matvec_rows4", kAnnulQ8VectorMatvecRows4Spv, kAnnulQ8VectorMatvecRows4SpvLen,
         &HeadState::vector_matvec_rows4_shader, &HeadState::vector_matvec_rows4_pipeline,
         &HeadState::pipeline_layout},
        {"q8_vector_matvec_rows4_cols16", kAnnulQ8VectorMatvecRows4Cols16Spv,
         kAnnulQ8VectorMatvecRows4Cols16SpvLen, &HeadState::vector_matvec_rows4_cols16_shader,
         &HeadState::vector_matvec_rows4_cols16_pipeline, &HeadState::pipeline_layout},
        {"q8_vector_matvec_rows8", kAnnulQ8VectorMatvecRows8Spv, kAnnulQ8VectorMatvecRows8SpvLen,
         &HeadState::vector_matvec_rows8_shader, &HeadState::vector_matvec_rows8_pipeline,
         &HeadState::pipeline_layout},
        {"q8_vector_matvec_rows16", kAnnulQ8VectorMatvecRows16Spv, kAnnulQ8VectorMatvecRows16SpvLen,
         &HeadState::vector_matvec_rows16_shader, &HeadState::vector_matvec_rows16_pipeline,
         &HeadState::pipeline_layout},
        {"q8_vector_matvec_rows4_winner", kAnnulQ8VectorMatvecRows4WinnerSpv,
         kAnnulQ8VectorMatvecRows4WinnerSpvLen, &HeadState::vector_matvec_rows4_winner_shader,
         &HeadState::vector_matvec_rows4_winner_pipeline, &HeadState::pipeline_layout},
    };
    for (const KernelSpec& k : scholar_matvec)
      if (!create_kernel(s, k)) return false;
  }
  shader_info.codeSize = kAnnulQ8_1ColumnQuantizeSpvLen;
  shader_info.pCode = reinterpret_cast<const std::uint32_t*>(
      kAnnulQ8_1ColumnQuantizeSpv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr,
                           &s->q8_1_quantize_shader) != VK_SUCCESS) {
    s->init_error = "vkCreateShaderModule Scholar head Q8_1 quantize failed";
    return false;
  }
  shader_info.codeSize = kAnnulQ8_0Q8_1MatvecSpvLen;
  shader_info.pCode = reinterpret_cast<const std::uint32_t*>(
      kAnnulQ8_0Q8_1MatvecSpv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr,
                           &s->q8_1_int_dot_shader) != VK_SUCCESS) {
    s->init_error = "vkCreateShaderModule Scholar head Q8_1 int-dot failed";
    return false;
  }
  shader_info.codeSize = kAnnulQ8_0Q8_1MatvecRows4SpvLen;
  shader_info.pCode = reinterpret_cast<const std::uint32_t*>(
      kAnnulQ8_0Q8_1MatvecRows4Spv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr,
                           &s->q8_1_int_dot_rows4_shader) != VK_SUCCESS) {
    s->init_error = "vkCreateShaderModule Scholar head Q8_1 rows4 int-dot failed";
    return false;
  }
  shader_info.codeSize = kAnnulQ8_1TopKReduceSpvLen;
  shader_info.pCode = reinterpret_cast<const std::uint32_t*>(
      kAnnulQ8_1TopKReduceSpv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr,
                           &s->q8_1_topk_reduce_shader) != VK_SUCCESS) {
    s->init_error = "vkCreateShaderModule Scholar head Q8_1 topk reduce failed";
    return false;
  }
  shader_info.codeSize = kAnnulQ8ExactCandidateRescoreSpvLen;
  shader_info.pCode = reinterpret_cast<const std::uint32_t*>(
      kAnnulQ8ExactCandidateRescoreSpv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr,
                           &s->exact_candidate_rescore_shader) != VK_SUCCESS) {
    s->init_error = "vkCreateShaderModule Scholar exact candidate rescore failed";
    return false;
  }
  shader_info.codeSize = kAnnulQ8ExactCandidateRescoreLanes16SpvLen;
  shader_info.pCode = reinterpret_cast<const std::uint32_t*>(
      kAnnulQ8ExactCandidateRescoreLanes16Spv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr,
                           &s->exact_candidate_rescore_lanes16_shader) != VK_SUCCESS) {
    s->init_error = "vkCreateShaderModule Scholar exact candidate rescore lanes16 failed";
    return false;
  }
  VkDescriptorSetLayoutBinding q8_1_quantize_bindings[2]{};
  for (std::uint32_t i = 0; i < 2; ++i) {
    q8_1_quantize_bindings[i].binding = i;
    q8_1_quantize_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    q8_1_quantize_bindings[i].descriptorCount = 1;
    q8_1_quantize_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  layout_info.bindingCount = 2;
  layout_info.pBindings = q8_1_quantize_bindings;
  if (vkCreateDescriptorSetLayout(s->device, &layout_info, nullptr,
                                  &s->q8_1_quantize_layout) != VK_SUCCESS) {
    s->init_error = "vkCreateDescriptorSetLayout Scholar head Q8_1 quantize failed";
    return false;
  }
  VkPushConstantRange q8_1_quantize_range{};
  q8_1_quantize_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  q8_1_quantize_range.size = sizeof(std::uint32_t) * 3;
  pipeline_layout_info.setLayoutCount = 1;
  pipeline_layout_info.pSetLayouts = &s->q8_1_quantize_layout;
  pipeline_layout_info.pushConstantRangeCount = 1;
  pipeline_layout_info.pPushConstantRanges = &q8_1_quantize_range;
  if (vkCreatePipelineLayout(s->device, &pipeline_layout_info, nullptr,
                             &s->q8_1_quantize_pipeline_layout) != VK_SUCCESS) {
    s->init_error = "vkCreatePipelineLayout Scholar head Q8_1 quantize failed";
    return false;
  }
  VkDescriptorSetLayoutBinding reduce_bindings[2]{};
  for (std::uint32_t i = 0; i < 2; ++i) {
    reduce_bindings[i].binding = i;
    reduce_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    reduce_bindings[i].descriptorCount = 1;
    reduce_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  layout_info.bindingCount = 2;
  layout_info.pBindings = reduce_bindings;
  if (vkCreateDescriptorSetLayout(s->device, &layout_info, nullptr,
                                  &s->reduce_layout) != VK_SUCCESS) {
    s->init_error = "vkCreateDescriptorSetLayout argmax reduce failed";
    return false;
  }
  VkPushConstantRange reduce_range{};
  reduce_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  reduce_range.size = sizeof(std::uint32_t) * 3;
  pipeline_layout_info.pSetLayouts = &s->reduce_layout;
  pipeline_layout_info.pPushConstantRanges = &reduce_range;
  if (vkCreatePipelineLayout(s->device, &pipeline_layout_info, nullptr,
                             &s->reduce_pipeline_layout) != VK_SUCCESS) {
    s->init_error = "vkCreatePipelineLayout argmax reduce failed";
    return false;
  }
  shader_info.codeSize = kAnnulGemma4SharedNormSpvLen;
  shader_info.pCode = reinterpret_cast<const std::uint32_t*>(
      kAnnulGemma4SharedNormSpv);
  if (vkCreateShaderModule(s->device, &shader_info, nullptr,
                           &s->final_norm_shader) != VK_SUCCESS) {
    s->init_error = "vkCreateShaderModule final RMS failed";
    return false;
  }
  VkDescriptorSetLayoutBinding norm_bindings[3]{};
  for (std::uint32_t i = 0; i < 3; ++i) {
    norm_bindings[i].binding = i;
    norm_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    norm_bindings[i].descriptorCount = 1;
    norm_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  layout_info.bindingCount = 3;
  layout_info.pBindings = norm_bindings;
  if (vkCreateDescriptorSetLayout(s->device, &layout_info, nullptr,
                                  &s->final_norm_layout) != VK_SUCCESS) {
    s->init_error = "vkCreateDescriptorSetLayout final RMS failed";
    return false;
  }
  VkPushConstantRange norm_range{};
  norm_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  norm_range.size = sizeof(std::uint32_t) * 3 + sizeof(float);
  pipeline_layout_info.setLayoutCount = 1;
  pipeline_layout_info.pSetLayouts = &s->final_norm_layout;
  pipeline_layout_info.pushConstantRangeCount = 1;
  pipeline_layout_info.pPushConstantRanges = &norm_range;
  if (vkCreatePipelineLayout(s->device, &pipeline_layout_info, nullptr,
                             &s->final_norm_pipeline_layout) != VK_SUCCESS) {
    s->init_error = "vkCreatePipelineLayout final RMS failed";
    return false;
  }

  VkDescriptorSetLayoutBinding exact_bindings[4]{};
  for (std::uint32_t i = 0; i < 4; ++i) {
    exact_bindings[i].binding = i;
    exact_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    exact_bindings[i].descriptorCount = 1;
    exact_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  layout_info.bindingCount = 4;
  layout_info.pBindings = exact_bindings;
  if (vkCreateDescriptorSetLayout(s->device, &layout_info, nullptr,
                                  &s->exact_candidate_layout) != VK_SUCCESS) {
    s->init_error = "vkCreateDescriptorSetLayout Scholar exact candidate rescore failed";
    return false;
  }
  VkPushConstantRange exact_range{};
  exact_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  exact_range.size = sizeof(std::uint32_t) * 6;
  pipeline_layout_info.setLayoutCount = 1;
  pipeline_layout_info.pSetLayouts = &s->exact_candidate_layout;
  pipeline_layout_info.pushConstantRangeCount = 1;
  pipeline_layout_info.pPushConstantRanges = &exact_range;
  if (vkCreatePipelineLayout(s->device, &pipeline_layout_info, nullptr,
                             &s->exact_candidate_pipeline_layout) != VK_SUCCESS) {
    s->init_error = "vkCreatePipelineLayout Scholar exact candidate rescore failed";
    return false;
  }

  // ── EVERY REMAINING KERNEL, THROUGH THE ONE DOOR ─────────────────────────────────────────────
  // Twelve hand-written creation blocks, scattered across 600 lines, are now this container. Placed
  // AFTER the last pipeline-layout creation because create_kernel asserts the layout exists -- an
  // ordering that used to be implicit in the line order and is now checked.
  //
  // The table was EXTRACTED FROM THIS FILE by a parser that refuses unless its count matches the real
  // call count. It caught itself three times: a global regex that crossed block boundaries, a
  // substring count that tallied error strings as calls, and a pattern requiring an underscore that
  // silently skipped `s->pipeline`. A hand-written table would have carried all three mistakes in.
  {
    const KernelSpec kernels[] = {
        {"q8headbatch", kAnnulQ8HeadBatchSpv, kAnnulQ8HeadBatchSpvLen,
         &HeadState::shader, &HeadState::pipeline, &HeadState::pipeline_layout},
        {"q8headbatchrows4", kAnnulQ8HeadBatchRows4Spv, kAnnulQ8HeadBatchRows4SpvLen,
         &HeadState::rows4_shader, &HeadState::rows4_pipeline, &HeadState::pipeline_layout},
        {"q8headbatchwide", kAnnulQ8HeadBatchWideSpv, kAnnulQ8HeadBatchWideSpvLen,
         &HeadState::wide_shader, &HeadState::wide_pipeline, &HeadState::pipeline_layout},
        {"q8_1columnquantize", kAnnulQ8_1ColumnQuantizeSpv, kAnnulQ8_1ColumnQuantizeSpvLen,
         &HeadState::q8_1_quantize_shader, &HeadState::q8_1_quantize_pipeline, &HeadState::q8_1_quantize_pipeline_layout},
        {"q8_0q8_1matvec", kAnnulQ8_0Q8_1MatvecSpv, kAnnulQ8_0Q8_1MatvecSpvLen,
         &HeadState::q8_1_int_dot_shader, &HeadState::q8_1_int_dot_pipeline, &HeadState::pipeline_layout},
        {"q8_0q8_1matvecrows4", kAnnulQ8_0Q8_1MatvecRows4Spv, kAnnulQ8_0Q8_1MatvecRows4SpvLen,
         &HeadState::q8_1_int_dot_rows4_shader, &HeadState::q8_1_int_dot_rows4_pipeline, &HeadState::pipeline_layout},
        {"q8_1topkreduce", kAnnulQ8_1TopKReduceSpv, kAnnulQ8_1TopKReduceSpvLen,
         &HeadState::q8_1_topk_reduce_shader, &HeadState::q8_1_topk_reduce_pipeline, &HeadState::reduce_pipeline_layout},
        {"q8argmaxreduce", kAnnulQ8ArgmaxReduceSpv, kAnnulQ8ArgmaxReduceSpvLen,
         &HeadState::reduce_shader, &HeadState::reduce_pipeline, &HeadState::reduce_pipeline_layout},
        {"q8pairargmaxreduce", kAnnulQ8PairArgmaxReduceSpv, kAnnulQ8PairArgmaxReduceSpvLen,
         &HeadState::pair_reduce_shader, &HeadState::pair_reduce_pipeline, &HeadState::reduce_pipeline_layout},
        {"gemma4sharednorm", kAnnulGemma4SharedNormSpv, kAnnulGemma4SharedNormSpvLen,
         &HeadState::final_norm_shader, &HeadState::final_norm_pipeline, &HeadState::final_norm_pipeline_layout},
        {"q8exactcandidaterescore", kAnnulQ8ExactCandidateRescoreSpv, kAnnulQ8ExactCandidateRescoreSpvLen,
         &HeadState::exact_candidate_rescore_shader, &HeadState::exact_candidate_rescore_pipeline, &HeadState::exact_candidate_pipeline_layout},
        {"q8exactcandidaterescorelanes16", kAnnulQ8ExactCandidateRescoreLanes16Spv, kAnnulQ8ExactCandidateRescoreLanes16SpvLen,
         &HeadState::exact_candidate_rescore_lanes16_shader, &HeadState::exact_candidate_rescore_lanes16_pipeline, &HeadState::exact_candidate_pipeline_layout},
    };
    for (const KernelSpec& k : kernels)
      if (!create_kernel(s, k)) return false;
  }

  VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 25};
  VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pool_info.maxSets = 9;
  pool_info.poolSizeCount = 1;
  pool_info.pPoolSizes = &pool_size;
  if (vkCreateDescriptorPool(s->device, &pool_info, nullptr, &s->descriptor_pool) !=
      VK_SUCCESS) {
    s->init_error = "vkCreateDescriptorPool failed";
    return false;
  }
  VkDescriptorSetAllocateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  set_info.descriptorPool = s->descriptor_pool;
  set_info.descriptorSetCount = 1;
  set_info.pSetLayouts = &s->layout;
  if (vkAllocateDescriptorSets(s->device, &set_info, &s->descriptor_set) !=
      VK_SUCCESS) {
    s->init_error = "vkAllocateDescriptorSets failed";
    return false;
  }
  set_info.pSetLayouts = &s->q8_1_quantize_layout;
  if (vkAllocateDescriptorSets(s->device, &set_info,
                               &s->q8_1_quantize_descriptor_set) != VK_SUCCESS) {
    s->init_error = "vkAllocateDescriptorSets Scholar head Q8_1 quantize failed";
    return false;
  }
  set_info.pSetLayouts = &s->reduce_layout;
  if (vkAllocateDescriptorSets(s->device, &set_info,
                               &s->reduce_descriptor_set) != VK_SUCCESS) {
    s->init_error = "vkAllocateDescriptorSets argmax reduce failed";
    return false;
  }
  if (vkAllocateDescriptorSets(s->device, &set_info,
                               &s->topk_reduce_descriptor_set) != VK_SUCCESS) {
    s->init_error = "vkAllocateDescriptorSets Scholar head Q8_1 topk reduce failed";
    return false;
  }
  set_info.pSetLayouts = &s->exact_candidate_layout;
  if (vkAllocateDescriptorSets(s->device, &set_info,
                               &s->exact_candidate_descriptor_set) != VK_SUCCESS) {
    s->init_error = "vkAllocateDescriptorSets Scholar exact candidate rescore failed";
    return false;
  }
  set_info.pSetLayouts = &s->final_norm_layout;
  if (vkAllocateDescriptorSets(s->device, &set_info,
                               &s->final_norm_descriptor_set) != VK_SUCCESS) {
    s->init_error = "vkAllocateDescriptorSets final RMS failed";
    return false;
  }
  const VkDescriptorSetLayout batch3_layouts[3] = {s->layout, s->layout,
                                                   s->layout};
  set_info.pSetLayouts = batch3_layouts;
  set_info.descriptorSetCount = 3;
  if (vkAllocateDescriptorSets(s->device, &set_info,
                               s->batch3_descriptor_sets) != VK_SUCCESS) {
    s->init_error = "vkAllocateDescriptorSets batch3 failed";
    return false;
  }
  VkCommandPoolCreateInfo command_pool_info{
      VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  command_pool_info.queueFamilyIndex = s->queue_family;
  command_pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  if (vkCreateCommandPool(s->device, &command_pool_info, nullptr,
                          &s->command_pool) != VK_SUCCESS) {
    s->init_error = "vkCreateCommandPool failed";
    return false;
  }
  VkCommandBufferAllocateInfo command_info{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  command_info.commandPool = s->command_pool;
  command_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  command_info.commandBufferCount = 2;
  VkCommandBuffer commands[2]{VK_NULL_HANDLE, VK_NULL_HANDLE};
  if (vkAllocateCommandBuffers(s->device, &command_info, commands) !=
      VK_SUCCESS) {
    s->init_error = "vkAllocateCommandBuffers failed";
    return false;
  }
  s->command = commands[0];
  s->batch3_command = commands[1];
  command_info.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
  command_info.commandBufferCount = 2;
  VkCommandBuffer secondary_commands[2]{VK_NULL_HANDLE, VK_NULL_HANDLE};
  if (vkAllocateCommandBuffers(s->device, &command_info,
                               secondary_commands) != VK_SUCCESS) {
    s->init_error = "vkAllocateCommandBuffers secondary failed";
    return false;
  }
  s->batch3_secondary_command = secondary_commands[0];
  s->final_secondary_command = secondary_commands[1];
  s->initialized = true;
  return true;
}

std::uint64_t q8_row_bytes(std::uint64_t cols) {
  return (cols / static_cast<std::uint64_t>(kQ8_0Qk)) *
         static_cast<std::uint64_t>(kQ8_0BlockBytes);
}

ResidentWeight* acquire_resident_weight(
    HeadState* s, const unsigned char* source, std::uint64_t raw_bytes,
    std::uint64_t padded_bytes, std::uint64_t map_bytes, std::uint64_t offset,
    bool* cache_hit) {
  if (!s || !source || !cache_hit) return nullptr;
  for (auto& entry : s->weights) {
    if (entry.source == source && entry.bytes == raw_bytes &&
        entry.map_bytes == map_bytes && entry.offset == offset) {
      if (!make_or_grow_buffer(s, &entry.buffer, padded_bytes)) return nullptr;
      *cache_hit = true;
      return &entry;
    }
  }
  s->weights.emplace_back();
  auto& entry = s->weights.back();
  if (!make_or_grow_buffer(s, &entry.buffer, padded_bytes)) {
    s->weights.pop_back();
    return nullptr;
  }
  std::memset(entry.buffer.mapped, 0, static_cast<std::size_t>(padded_bytes));
  std::memcpy(entry.buffer.mapped, source, static_cast<std::size_t>(raw_bytes));
  entry.source = source;
  entry.bytes = raw_bytes;
  entry.map_bytes = map_bytes;
  entry.offset = offset;
  *cache_hit = false;
  return &entry;
}

}  // namespace

Q8ArgmaxBatchResult run_q8_0_argmax_batch_vulkan_resident(
    const WeightBind& bind, const std::string& tensor_name,
    const std::vector<const float*>& xs, std::uint64_t max_rows) {
  Q8ArgmaxBatchResult out;
  out.backend = "vulkan_resident";
  out.batch = xs.size();
  if (!bind.bound || !bind.map_base || xs.empty()) {
    out.note = "WeightBind not bound or empty head batch";
    return out;
  }
  const bool wide = xs.size() > 16;
  if (xs.size() > 48 || (wide && (xs.size() & 3u) != 0u)) {
    out.note = wide ? "H1 wide batch requires B24/B36/B48"
                    : "H1 batch size unsupported";
    return out;
  }
  const std::uint64_t stride = wide ? ((xs.size() + 3ull) & ~3ull) : 16ull;
  const BoundTensor* tensor = find_tensor(bind, tensor_name);
  if (!tensor || tensor->type != kGgmlTypeQ8_0 || tensor->ne[1] == 0 ||
      tensor->ne[0] == 0 ||
      tensor->ne[0] % static_cast<std::uint64_t>(kQ8_0Qk) != 0) {
    out.note = "invalid Q8_0 head tensor";
    return out;
  }
  for (const auto* x : xs) {
    if (!x) {
      out.note = "null hidden row";
      return out;
    }
  }
  const auto row_bytes = q8_row_bytes(tensor->ne[0]);
  std::uint64_t rows = tensor->ne[1];
  if (max_rows > 0 && max_rows < rows) rows = max_rows;
  const auto map_bytes = tensor_shard_map_bytes(bind, *tensor);
  const auto data_base = tensor_shard_data_base(bind, *tensor);
  const auto absolute = data_base + tensor->offset;
  if (absolute >= map_bytes || row_bytes == 0) {
    out.note = "head tensor lies outside mapped shard";
    return out;
  }
  rows = std::min(rows, (map_bytes - absolute) / row_bytes);
  if (rows == 0 || rows > std::numeric_limits<std::uint32_t>::max()) {
    out.note = "head row count unsupported";
    return out;
  }
  const auto nblocks = tensor->ne[0] / static_cast<std::uint64_t>(kQ8_0Qk);
  if (nblocks > std::numeric_limits<std::uint32_t>::max()) {
    out.note = "head block count unsupported";
    return out;
  }
  const unsigned char* source = tensor_data_ptr(bind, *tensor);
  if (!source) {
    out.note = "head tensor data pointer null";
    return out;
  }
  const std::uint64_t raw_weight_bytes = rows * row_bytes;
  const std::uint64_t padded_weight_bytes = (raw_weight_bytes + 3ull) & ~3ull;
  // H1 column-major. B16 retains its incumbent stride; the wide arm expands
  // the same layout to B24/B36/B48 without a CPU-owned hidden surface.
  const std::uint64_t hidden_bytes =
      stride * tensor->ne[0] * sizeof(float);
  const std::uint64_t logits_bytes = xs.size() * rows * sizeof(float);
  const std::uint64_t winners_bytes = xs.size() * 2ull * sizeof(std::uint32_t);

  std::lock_guard<std::mutex> lock(state_mutex());
  HeadState& s = state();
  if (!init_state(&s)) {
    out.note = s.init_error.empty() ? "Vulkan head init failed" : s.init_error;
    return out;
  }
  if (!make_or_grow_buffer(&s, &s.hidden, hidden_bytes) ||
      !make_or_grow_buffer(&s, &s.logits, logits_bytes) ||
      !make_or_grow_buffer(&s, &s.winners, winners_bytes)) {
    out.note = "Vulkan resident head buffer allocation failed";
    return out;
  }

  bool same_weight = false;
  auto* resident = acquire_resident_weight(
      &s, source, raw_weight_bytes, padded_weight_bytes, map_bytes, absolute,
      &same_weight);
  if (!resident) {
    out.note = "Vulkan resident head weight allocation failed";
    return out;
  }
  out.cold = !same_weight;
  out.residency_hit = same_weight;
  if (!same_weight) {
    out.weight_upload_bytes = raw_weight_bytes;
  }
  auto* hidden = static_cast<float*>(s.hidden.mapped);
  // The shader only publishes lanes [0,batch); every one of those cells is
  // overwritten below.  Do not scrub the stride padding or the fully
  // overwritten logits/winner surfaces on every decode tick.
  for (std::uint64_t column = 0; column < tensor->ne[0]; ++column)
    for (std::size_t b = 0; b < xs.size(); ++b)
      hidden[column * stride + b] = xs[b][column];

  VkDescriptorBufferInfo infos[3]{};
  infos[0] = {resident->buffer.buffer, 0, padded_weight_bytes};
  infos[1] = {s.hidden.buffer, 0, hidden_bytes};
  infos[2] = {s.logits.buffer, 0, logits_bytes};
  VkWriteDescriptorSet writes[3]{};
  for (std::uint32_t i = 0; i < 3; ++i) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = s.descriptor_set;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &infos[i];
  }
  vkUpdateDescriptorSets(s.device, 3, writes, 0, nullptr);
  VkDescriptorBufferInfo reduce_infos[2]{};
  reduce_infos[0] = {s.logits.buffer, 0, logits_bytes};
  reduce_infos[1] = {s.winners.buffer, 0, winners_bytes};
  VkWriteDescriptorSet reduce_writes[2]{};
  for (std::uint32_t i = 0; i < 2; ++i) {
    reduce_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    reduce_writes[i].dstSet = s.reduce_descriptor_set;
    reduce_writes[i].dstBinding = i;
    reduce_writes[i].descriptorCount = 1;
    reduce_writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    reduce_writes[i].pBufferInfo = &reduce_infos[i];
  }
  vkUpdateDescriptorSets(s.device, 2, reduce_writes, 0, nullptr);

  const std::uint32_t push[5] = {static_cast<std::uint32_t>(rows),
                                 static_cast<std::uint32_t>(nblocks),
                                 static_cast<std::uint32_t>(row_bytes),
                                 static_cast<std::uint32_t>(xs.size()),
                                 static_cast<std::uint32_t>(stride)};
  vkResetCommandBuffer(s.command, 0);
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (vkBeginCommandBuffer(s.command, &begin) != VK_SUCCESS) {
    out.note = "vkBeginCommandBuffer failed";
    return out;
  }
  vkCmdBindPipeline(s.command, VK_PIPELINE_BIND_POINT_COMPUTE,
                    wide ? s.wide_pipeline : s.pipeline);
  vkCmdBindDescriptorSets(s.command, VK_PIPELINE_BIND_POINT_COMPUTE,
                          s.pipeline_layout, 0, 1, &s.descriptor_set, 0, nullptr);
  vkCmdPushConstants(s.command, s.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                     0, sizeof(push), push);
  vkCmdDispatch(s.command, static_cast<std::uint32_t>(rows), 1, 1);
  VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(s.command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier,
                       0, nullptr, 0, nullptr);
  vkCmdBindPipeline(s.command, VK_PIPELINE_BIND_POINT_COMPUTE,
                    s.reduce_pipeline);
  vkCmdBindDescriptorSets(s.command, VK_PIPELINE_BIND_POINT_COMPUTE,
                          s.reduce_pipeline_layout, 0, 1,
                          &s.reduce_descriptor_set, 0, nullptr);
  const std::uint32_t reduce_push[2] = {
      static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(xs.size())};
  vkCmdPushConstants(s.command, s.reduce_pipeline_layout,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(reduce_push),
                     reduce_push);
  vkCmdDispatch(s.command, static_cast<std::uint32_t>(xs.size()), 1, 1);
  if (vkEndCommandBuffer(s.command) != VK_SUCCESS) {
    out.note = "vkEndCommandBuffer failed";
    return out;
  }
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &s.command;
  const auto started = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> queue_lock(shared_vulkan_runtime().queue_mutex);
  if (vkQueueSubmit(s.queue, 1, &submit, VK_NULL_HANDLE) != VK_SUCCESS) {
    out.note = "vkQueueSubmit failed";
    return out;
  }
  if (vkQueueWaitIdle(s.queue) != VK_SUCCESS) {
    out.note = "vkQueueWaitIdle failed";
    return out;
  }
  const auto ended = std::chrono::steady_clock::now();

  const auto* winners = static_cast<const std::uint32_t*>(s.winners.mapped);
  out.argmax.assign(xs.size(), 0);
  out.out_max.assign(xs.size(), -std::numeric_limits<float>::infinity());
  for (std::size_t b = 0; b < xs.size(); ++b) {
    std::memcpy(&out.out_max[b], &winners[b * 2], sizeof(float));
    out.argmax[b] = winners[b * 2 + 1];
  }
  out.ok = true;
  out.rows_done = rows;
  out.cols = tensor->ne[0];
  // One stationary device traversal of each Q8 row serves all B hidden rows.
  out.bytes_read = raw_weight_bytes;
  out.wall_ms = std::chrono::duration<double, std::milli>(ended - started).count();
  out.submissions = 1;
  out.waits = 1;
  std::ostringstream note;
  note << "H1d Vulkan resident Q8 head B=" << xs.size() << " rows=" << rows
       << " stride=" << stride
       << " weight_once_per_row=true hidden_layout=column-major-vec4 device="
       << s.device_name
       << (same_weight ? " warm_upload=0" : " cold_upload=1")
       << " device_argmax=true host_logits=0 dispatch=2 submit=1 wait=1";
  out.note = note.str();
  return out;
}

Q8ResidentHeadRecordResult
record_q8_0_rms_argmax_vulkan_resident_secondary(
    const WeightBind& bind, const std::string& head_tensor,
    const std::string& norm_tensor, VkBuffer hidden_state,
    std::uint32_t batch, std::uint32_t width, std::string* error) {
  Q8ResidentHeadRecordResult out;
  auto fail = [&](const std::string& note) {
    out.note = note;
    if (error) *error = note;
    return out;
  };
  if (!bind.bound || !bind.map_base || hidden_state == VK_NULL_HANDLE ||
      batch == 0 || batch > 48 || (batch > 16 && (batch & 3u) != 0u))
    return fail("invalid resident final-head input");
  const auto* head = find_tensor(bind, head_tensor);
  const auto* norm = find_tensor(bind, norm_tensor);
  if (!head || head->type != kGgmlTypeQ8_0 || head->ne[0] == 0 ||
      head->ne[0] % static_cast<std::uint64_t>(kQ8_0Qk) != 0 ||
      !norm || norm->type != 0 || norm->ne[0] < width ||
      head->ne[0] != width)
    return fail("resident final-head tensor geometry mismatch");
  const auto rows = head->ne[1];
  std::uint32_t rows_per_group = 1;
  if (!head_rows_per_group(batch, &rows_per_group, error))
    return fail(error == nullptr ? "Gemma head row geometry invalid" : *error);
  const auto row_bytes = q8_row_bytes(width);
  const auto map_bytes = tensor_shard_map_bytes(bind, *head);
  const auto absolute = tensor_shard_data_base(bind, *head) + head->offset;
  if (absolute >= map_bytes || row_bytes == 0)
    return fail("resident final-head tensor lies outside mapped shard");
  const auto bounded_rows =
      std::min(rows, (map_bytes - absolute) / row_bytes);
  if (bounded_rows == 0 ||
      bounded_rows > std::numeric_limits<std::uint32_t>::max())
    return fail("resident final-head row count unsupported");
  const auto* head_source = tensor_data_ptr(bind, *head);
  const auto* norm_source = tensor_data_ptr(bind, *norm);
  if (!head_source || !norm_source) return fail("resident final-head data null");

  std::lock_guard<std::mutex> lock(state_mutex());
  HeadState& s = state();
  if (!init_state(&s))
    return fail(s.init_error.empty() ? "Vulkan final-head init failed"
                                    : s.init_error);
  const bool vector_matvec = scholar_q8_vector_matvec(batch);
  const bool q8_1_int_dot = scholar_head_q8_1_int_dot(batch);
  const std::uint32_t q8_1_exact_topk = scholar_head_q8_1_exact_topk(batch);
  if (q8_1_exact_topk == std::numeric_limits<std::uint32_t>::max())
    return fail("ANNUL_GEMMA4_HEAD_Q8_1_EXACT_TOPK must be 0, 1, 32, 256, 384, 512, 640, 768, or 1024");
  if (q8_1_int_dot && !vector_matvec)
    return fail("ANNUL_GEMMA4_HEAD_Q8_1_INT_DOT requires Scholar vector head DMMV");
  if (q8_1_exact_topk != 0 && !q8_1_int_dot)
    return fail("ANNUL_GEMMA4_HEAD_Q8_1_EXACT_TOPK requires Q8_1 int-dot head");
  if (rows_per_group != 1 && !vector_matvec)
    return fail("ANNUL_GEMMA4_HEAD_ROWS_PER_GROUP>1 requires Scholar vector head DMMV");
  const bool rows4_cols16 =
      scholar_head_rows4_cols16(batch, rows_per_group, vector_matvec);
  const bool partial_argmax =
      scholar_head_partial_argmax(batch, rows_per_group, vector_matvec);
  if (q8_1_int_dot && partial_argmax)
    return fail("ANNUL_GEMMA4_HEAD_Q8_1_INT_DOT excludes partial argmax");
  const std::uint64_t stride =
      vector_matvec ? 1u : (batch > 16 ? ((batch + 3u) & ~3u) : 16u);
  const VkDeviceSize normalized_bytes = stride * width * sizeof(float);
  const VkDeviceSize hidden_input_bytes =
      VkDeviceSize(batch) * width * sizeof(float);
  const VkDeviceSize q8_1_hidden_bytes =
      q8_1_int_dot ? VkDeviceSize(batch) * (width / kQ8_0Qk) * 9u * sizeof(std::uint32_t) : 0u;
  const VkDeviceSize q8_1_candidate_bytes =
      q8_1_exact_topk != 0 ? VkDeviceSize(batch) * q8_1_exact_topk * 2u * sizeof(std::uint32_t) : 0u;
  const VkDeviceSize norm_bytes = VkDeviceSize(width) * sizeof(float);
  const VkDeviceSize raw_head_bytes = bounded_rows * row_bytes;
  const VkDeviceSize padded_head_bytes = (raw_head_bytes + 3u) & ~3u;
  const VkDeviceSize partial_winner_count =
      partial_argmax ? (bounded_rows + rows_per_group - 1u) / rows_per_group
                     : 0u;
  const VkDeviceSize logits_bytes =
      partial_argmax ? partial_winner_count * 2u * sizeof(std::uint32_t)
                     : VkDeviceSize(batch) * bounded_rows * sizeof(float);
  const VkDeviceSize winners_bytes = VkDeviceSize(batch) * 2u * sizeof(std::uint32_t);
  if (!make_or_grow_buffer(&s, &s.hidden, normalized_bytes) ||
      (q8_1_int_dot && !make_or_grow_buffer(&s, &s.q8_1_hidden, q8_1_hidden_bytes)) ||
      (q8_1_exact_topk != 0 && !make_or_grow_buffer(&s, &s.candidates, q8_1_candidate_bytes)) ||
      !make_or_grow_buffer(&s, &s.logits, logits_bytes) ||
      !make_or_grow_buffer(&s, &s.winners, winners_bytes) ||
      !make_or_grow_buffer(&s, &s.final_norm_weight, norm_bytes))
    return fail("resident final-head buffer allocation failed");
  if (s.final_norm_weight_source != norm_source ||
      s.final_norm_weight_bytes != norm_bytes) {
    std::memcpy(s.final_norm_weight.mapped, norm_source,
                static_cast<std::size_t>(norm_bytes));
    s.final_norm_weight_source = norm_source;
    s.final_norm_weight_bytes = norm_bytes;
  }
  bool head_cache_hit = false;
  auto* resident_head = acquire_resident_weight(
      &s, head_source, raw_head_bytes, padded_head_bytes, map_bytes, absolute,
      &head_cache_hit);
  if (!resident_head) return fail("resident final-head weight allocation failed");

  VkDescriptorBufferInfo norm_infos[3]{
      {hidden_state, 0, hidden_input_bytes},
      {s.final_norm_weight.buffer, 0, norm_bytes},
      {s.hidden.buffer, 0, normalized_bytes}};
  VkWriteDescriptorSet norm_writes[3]{};
  for (std::uint32_t i = 0; i < 3; ++i) {
    norm_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    norm_writes[i].dstSet = s.final_norm_descriptor_set;
    norm_writes[i].dstBinding = i;
    norm_writes[i].descriptorCount = 1;
    norm_writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    norm_writes[i].pBufferInfo = &norm_infos[i];
  }
  vkUpdateDescriptorSets(s.device, 3, norm_writes, 0, nullptr);

  VkDescriptorBufferInfo head_infos[3]{
      {resident_head->buffer.buffer, 0, padded_head_bytes},
      {q8_1_int_dot ? s.q8_1_hidden.buffer : s.hidden.buffer, 0,
       q8_1_int_dot ? q8_1_hidden_bytes : normalized_bytes},
      {s.logits.buffer, 0, logits_bytes}};
  VkWriteDescriptorSet head_writes[3]{};
  for (std::uint32_t i = 0; i < 3; ++i) {
    head_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    head_writes[i].dstSet = s.descriptor_set;
    head_writes[i].dstBinding = i;
    head_writes[i].descriptorCount = 1;
    head_writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    head_writes[i].pBufferInfo = &head_infos[i];
  }
  vkUpdateDescriptorSets(s.device, 3, head_writes, 0, nullptr);
  if (q8_1_int_dot) {
    VkDescriptorBufferInfo quant_infos[2]{
        {s.hidden.buffer, 0, normalized_bytes},
        {s.q8_1_hidden.buffer, 0, q8_1_hidden_bytes}};
    VkWriteDescriptorSet quant_writes[2]{};
    for (std::uint32_t i = 0; i < 2; ++i) {
      quant_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      quant_writes[i].dstSet = s.q8_1_quantize_descriptor_set;
      quant_writes[i].dstBinding = i;
      quant_writes[i].descriptorCount = 1;
      quant_writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      quant_writes[i].pBufferInfo = &quant_infos[i];
    }
    vkUpdateDescriptorSets(s.device, 2, quant_writes, 0, nullptr);
  }
  VkDescriptorBufferInfo reduce_infos[2]{{s.logits.buffer, 0, logits_bytes},
                                         {s.winners.buffer, 0, winners_bytes}};
  VkWriteDescriptorSet reduce_writes[2]{};
  for (std::uint32_t i = 0; i < 2; ++i) {
    reduce_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    reduce_writes[i].dstSet = s.reduce_descriptor_set;
    reduce_writes[i].dstBinding = i;
    reduce_writes[i].descriptorCount = 1;
    reduce_writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    reduce_writes[i].pBufferInfo = &reduce_infos[i];
  }
  vkUpdateDescriptorSets(s.device, 2, reduce_writes, 0, nullptr);
  if (q8_1_exact_topk != 0) {
    VkDescriptorBufferInfo topk_infos[2]{{s.logits.buffer, 0, logits_bytes},
                                         {s.candidates.buffer, 0, q8_1_candidate_bytes}};
    VkWriteDescriptorSet topk_writes[2]{};
    for (std::uint32_t i = 0; i < 2; ++i) {
      topk_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      topk_writes[i].dstSet = s.topk_reduce_descriptor_set;
      topk_writes[i].dstBinding = i;
      topk_writes[i].descriptorCount = 1;
      topk_writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      topk_writes[i].pBufferInfo = &topk_infos[i];
    }
    vkUpdateDescriptorSets(s.device, 2, topk_writes, 0, nullptr);
    VkDescriptorBufferInfo exact_infos[4]{
        {resident_head->buffer.buffer, 0, padded_head_bytes},
        {s.hidden.buffer, 0, normalized_bytes},
        {s.candidates.buffer, 0, q8_1_candidate_bytes},
        {s.logits.buffer, 0, logits_bytes}};
    VkWriteDescriptorSet exact_writes[4]{};
    for (std::uint32_t i = 0; i < 4; ++i) {
      exact_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      exact_writes[i].dstSet = s.exact_candidate_descriptor_set;
      exact_writes[i].dstBinding = i;
      exact_writes[i].descriptorCount = 1;
      exact_writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      exact_writes[i].pBufferInfo = &exact_infos[i];
    }
    vkUpdateDescriptorSets(s.device, 4, exact_writes, 0, nullptr);
  }

  const bool stage_timestamps = q8_head_stage_timestamps_enabled();
  constexpr std::uint32_t kHeadStageQueryCount = 4;
  if (stage_timestamps) {
    if (s.timestamp_period_ns <= 0.0f || s.timestamp_valid_bits == 0)
      return fail("resident final-head stage timestamps unsupported");
    if (s.final_head_stage_query_pool == VK_NULL_HANDLE) {
      VkQueryPoolCreateInfo query_info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      query_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
      query_info.queryCount = kHeadStageQueryCount;
      if (vkCreateQueryPool(s.device, &query_info, nullptr,
                            &s.final_head_stage_query_pool) != VK_SUCCESS)
        return fail("resident final-head stage query pool creation failed");
    }
  }

  const bool static_head_command = scholar_static_head_command(batch);
  std::uint64_t command_fingerprint = q8_resource_fingerprint(
      head_source, raw_head_bytes, map_bytes, absolute, bounded_rows, width);
  command_fingerprint ^= q8_resource_fingerprint(
      norm_source, norm_bytes, norm_bytes, 0, batch, width);
  command_fingerprint = q8_mix_fingerprint(
      command_fingerprint,
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(hidden_state)));
  command_fingerprint = q8_mix_fingerprint(command_fingerprint, batch);
  command_fingerprint = q8_mix_fingerprint(command_fingerprint, width);
  command_fingerprint = q8_mix_fingerprint(command_fingerprint, stride);
  command_fingerprint = q8_mix_fingerprint(command_fingerprint, rows_per_group);
  command_fingerprint = q8_mix_fingerprint(command_fingerprint, partial_argmax ? 1u : 0u);
  command_fingerprint = q8_mix_fingerprint(command_fingerprint, rows4_cols16 ? 1u : 0u);
  const bool q8_1_rows4_full =
      q8_1_int_dot && scholar_head_q8_1_rows4_full(batch, rows_per_group);
  const bool exact_rescore_lanes16 =
      q8_1_exact_topk != 0 && scholar_head_exact_rescore_lanes16(batch);
  command_fingerprint = q8_mix_fingerprint(command_fingerprint, q8_1_int_dot ? 1u : 0u);
  command_fingerprint = q8_mix_fingerprint(command_fingerprint, q8_1_rows4_full ? 1u : 0u);
  command_fingerprint = q8_mix_fingerprint(command_fingerprint, q8_1_exact_topk);
  command_fingerprint = q8_mix_fingerprint(command_fingerprint, exact_rescore_lanes16 ? 1u : 0u);
  command_fingerprint = q8_mix_fingerprint(command_fingerprint, stage_timestamps ? 1u : 0u);
  command_fingerprint = q8_mix_fingerprint(
      command_fingerprint,
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(resident_head->buffer.buffer)));
  command_fingerprint = q8_mix_fingerprint(
      command_fingerprint,
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(s.hidden.buffer)));
  command_fingerprint = q8_mix_fingerprint(
      command_fingerprint,
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(s.logits.buffer)));
  command_fingerprint = q8_mix_fingerprint(
      command_fingerprint,
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(s.candidates.buffer)));
  command_fingerprint = q8_mix_fingerprint(
      command_fingerprint,
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(s.winners.buffer)));
  const bool reuse_final_head_command =
      static_head_command && s.final_head_secondary_recorded &&
      s.final_head_secondary_fingerprint == command_fingerprint;

  VkCommandBuffer command = s.final_secondary_command;
  if (reuse_final_head_command) {
    out.ok = true;
    out.command = command;
    out.winners_buffer = s.winners.buffer;
    out.batch = batch;
    out.width = width;
    out.rows = static_cast<std::uint32_t>(bounded_rows);
    out.rows_per_group = rows_per_group;
    out.q8_vector_matvec = vector_matvec;
    out.rows4_cols16 = rows4_cols16;
    out.partial_argmax = partial_argmax;
    out.resource_fingerprint = command_fingerprint;
    if (stage_timestamps) {
      out.stage_query_pool = s.final_head_stage_query_pool;
      out.timestamp_period_ns = s.timestamp_period_ns;
      out.timestamp_valid_bits = s.timestamp_valid_bits;
      out.stage_query_count = kHeadStageQueryCount;
    }
    out.note = "resident final RMS + tied Q8 head static secondary reuse";
    return out;
  }

  vkResetCommandBuffer(command, 0);
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT |
                VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
  if (vkBeginCommandBuffer(command, &begin) != VK_SUCCESS)
    return fail("resident final-head command begin failed");
  auto head_stage_stamp = [&](std::uint32_t query) {
    if (stage_timestamps)
      vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          s.final_head_stage_query_pool, query);
  };
  if (stage_timestamps)
    vkCmdResetQueryPool(command, s.final_head_stage_query_pool, 0,
                        kHeadStageQueryCount);
  head_stage_stamp(0);
  struct NormPush {
    std::uint32_t batch;
    std::uint32_t width;
    std::uint32_t stride;
    float epsilon;
  } norm_push{batch, width, static_cast<std::uint32_t>(stride), 1e-6f};
  vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                    s.final_norm_pipeline);
  vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                          s.final_norm_pipeline_layout, 0, 1,
                          &s.final_norm_descriptor_set, 0, nullptr);
  vkCmdPushConstants(command, s.final_norm_pipeline_layout,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(norm_push),
                     &norm_push);
  vkCmdDispatch(command, batch, 1, 1);
  VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier,
                       0, nullptr, 0, nullptr);
  head_stage_stamp(1);
  if (q8_1_int_dot) {
    const std::uint32_t quant_push[3] = {
        batch, static_cast<std::uint32_t>(width / kQ8_0Qk),
        static_cast<std::uint32_t>(stride)};
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                      s.q8_1_quantize_pipeline);
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                            s.q8_1_quantize_pipeline_layout, 0, 1,
                            &s.q8_1_quantize_descriptor_set, 0, nullptr);
    vkCmdPushConstants(command, s.q8_1_quantize_pipeline_layout,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(quant_push),
                       quant_push);
    vkCmdDispatch(command,
                  (batch * static_cast<std::uint32_t>(width / kQ8_0Qk) + 7u) / 8u,
                  1, 1);
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier,
                         0, nullptr, 0, nullptr);
  }
  const std::uint32_t head_push[5] = {
      static_cast<std::uint32_t>(bounded_rows),
      static_cast<std::uint32_t>(width / kQ8_0Qk),
      static_cast<std::uint32_t>(row_bytes), batch,
      static_cast<std::uint32_t>(stride)};
  // SELECT FIRST, THEN CHECK. A pipeline left VK_NULL_HANDLE means its kernel is an unwritten
  // placeholder that init deliberately skipped. Binding a null pipeline is undefined behaviour, and
  // the default path below (wide/rows4/base) uses only kernels that exist -- so the check belongs
  // here, where "missing" and "missing AND actually needed" can finally be told apart.
  const VkPipeline selected =
      q8_1_int_dot ? (q8_1_rows4_full ? s.q8_1_int_dot_rows4_pipeline
                                       : s.q8_1_int_dot_pipeline)
      : partial_argmax ? s.vector_matvec_rows4_winner_pipeline
      : rows4_cols16 ? s.vector_matvec_rows4_cols16_pipeline
      : vector_matvec ? (rows_per_group == 16 ? s.vector_matvec_rows16_pipeline
                                             : (rows_per_group == 8 ? s.vector_matvec_rows8_pipeline
                                                                    : (rows_per_group == 4 ? s.vector_matvec_rows4_pipeline
                                                                                           : (rows_per_group == 2 ? s.vector_matvec_rows2_pipeline
                                                                                                                  : s.vector_matvec_pipeline))))
                      : (batch > 16 ? s.wide_pipeline
                                    : (rows_per_group == 4 ? s.rows4_pipeline
                                                           : s.pipeline));
  if (selected == VK_NULL_HANDLE) {
    // REFUSE BY NAME. Everything this file learned today says a silent wrong-or-absent kernel is worse
    // than a loud stop: an empty module segfaulted the driver, and a slot holding a COPY of another
    // kernel would have returned believable wrong numbers.
    std::string names;
    for (const std::string& n : s.absent_kernels) {
      if (!names.empty()) names += ", ";
      names += n;
    }
    return fail("device path refused: the kernel this call selected is an unwritten placeholder. "
                "absent kernels: " +
                (names.empty() ? std::string("(none recorded)") : names));
  }
  vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, selected);
  vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                          s.pipeline_layout, 0, 1, &s.descriptor_set, 0,
                          nullptr);
  vkCmdPushConstants(command, s.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                     0, sizeof(head_push), head_push);
  vkCmdDispatch(command,
                (static_cast<std::uint32_t>(bounded_rows) + rows_per_group - 1u) /
                    rows_per_group,
                1, 1);
  vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier,
                       0, nullptr, 0, nullptr);
  if (q8_1_exact_topk != 0) {
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                      s.q8_1_topk_reduce_pipeline);
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                            s.reduce_pipeline_layout, 0, 1,
                            &s.topk_reduce_descriptor_set, 0, nullptr);
    const std::uint32_t topk_push[3] = {
        static_cast<std::uint32_t>(bounded_rows), batch, q8_1_exact_topk};
    vkCmdPushConstants(command, s.reduce_pipeline_layout,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(topk_push),
                       topk_push);
    vkCmdDispatch(command, q8_1_exact_topk, batch, 1);
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier,
                         0, nullptr, 0, nullptr);
    const std::uint32_t exact_push[6] = {
        static_cast<std::uint32_t>(bounded_rows),
        static_cast<std::uint32_t>(width / kQ8_0Qk),
        static_cast<std::uint32_t>(row_bytes), batch,
        static_cast<std::uint32_t>(stride), q8_1_exact_topk};
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                      exact_rescore_lanes16
                          ? s.exact_candidate_rescore_lanes16_pipeline
                          : s.exact_candidate_rescore_pipeline);
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                            s.exact_candidate_pipeline_layout, 0, 1,
                            &s.exact_candidate_descriptor_set, 0, nullptr);
    vkCmdPushConstants(command, s.exact_candidate_pipeline_layout,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(exact_push),
                       exact_push);
    vkCmdDispatch(command, q8_1_exact_topk, batch, 1);
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier,
                         0, nullptr, 0, nullptr);
  }
  head_stage_stamp(2);
  vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                    (partial_argmax || q8_1_exact_topk != 0) ? s.pair_reduce_pipeline
                                                             : s.reduce_pipeline);
  vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                          s.reduce_pipeline_layout, 0, 1,
                          &s.reduce_descriptor_set, 0, nullptr);
  const std::uint32_t reduce_push[2] = {
      static_cast<std::uint32_t>(q8_1_exact_topk != 0 ? q8_1_exact_topk
                                 : (partial_argmax ? partial_winner_count
                                                   : bounded_rows)),
      batch};
  vkCmdPushConstants(command, s.reduce_pipeline_layout,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(reduce_push),
                     reduce_push);
  vkCmdDispatch(command, batch, 1, 1);
  head_stage_stamp(3);
  if (vkEndCommandBuffer(command) != VK_SUCCESS)
    return fail("resident final-head command end failed");
  out.ok = true;
  out.command = command;
  out.winners_buffer = s.winners.buffer;
  out.batch = batch;
  out.width = width;
  out.rows = static_cast<std::uint32_t>(bounded_rows);
  out.rows_per_group = rows_per_group;
  out.q8_vector_matvec = vector_matvec;
  out.rows4_cols16 = rows4_cols16;
  out.partial_argmax = partial_argmax;
  out.resource_fingerprint = q8_resource_fingerprint(
      head_source, raw_head_bytes, map_bytes, absolute, bounded_rows, width);
  out.resource_fingerprint ^= q8_resource_fingerprint(
      norm_source, norm_bytes, norm_bytes, 0, batch, width);
  out.resource_fingerprint = q8_mix_fingerprint(
      out.resource_fingerprint,
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(hidden_state)));
  out.resource_fingerprint = q8_mix_fingerprint(out.resource_fingerprint, batch);
  out.resource_fingerprint = q8_mix_fingerprint(out.resource_fingerprint, width);
  out.resource_fingerprint = q8_mix_fingerprint(out.resource_fingerprint, stride);
  out.resource_fingerprint = q8_mix_fingerprint(out.resource_fingerprint, rows_per_group);
  out.resource_fingerprint = q8_mix_fingerprint(out.resource_fingerprint, partial_argmax ? 1u : 0u);
  out.resource_fingerprint = q8_mix_fingerprint(out.resource_fingerprint, rows4_cols16 ? 1u : 0u);
  out.resource_fingerprint = q8_mix_fingerprint(out.resource_fingerprint, q8_1_int_dot ? 1u : 0u);
  out.resource_fingerprint = q8_mix_fingerprint(out.resource_fingerprint, q8_1_exact_topk);
  out.resource_fingerprint = q8_mix_fingerprint(out.resource_fingerprint, exact_rescore_lanes16 ? 1u : 0u);
  out.resource_fingerprint = q8_mix_fingerprint(out.resource_fingerprint, stage_timestamps ? 1u : 0u);
  out.resource_fingerprint = q8_mix_fingerprint(
      out.resource_fingerprint,
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(resident_head->buffer.buffer)));
  out.resource_fingerprint = q8_mix_fingerprint(
      out.resource_fingerprint,
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(s.hidden.buffer)));
  out.resource_fingerprint = q8_mix_fingerprint(
      out.resource_fingerprint,
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(s.logits.buffer)));
  out.resource_fingerprint = q8_mix_fingerprint(
      out.resource_fingerprint,
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(s.candidates.buffer)));
  out.resource_fingerprint = q8_mix_fingerprint(
      out.resource_fingerprint,
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(s.winners.buffer)));
  if (stage_timestamps) {
    out.stage_query_pool = s.final_head_stage_query_pool;
    out.timestamp_period_ns = s.timestamp_period_ns;
    out.timestamp_valid_bits = s.timestamp_valid_bits;
    out.stage_query_count = kHeadStageQueryCount;
  }
  if (static_head_command) {
    s.final_head_secondary_recorded = true;
    s.final_head_secondary_fingerprint = out.resource_fingerprint;
  } else {
    s.final_head_secondary_recorded = false;
    s.final_head_secondary_fingerprint = 0;
  }
  out.note = static_head_command
                 ? (rows4_cols16
                        ? "resident final RMS + Scholar static Q8 rows4 cols16 head secondary"
                        : "resident final RMS + Scholar static Q8 head secondary")
                 : (rows4_cols16
                 ? "resident final RMS + Scholar Q8 rows4 cols16 head secondary"
                 : (q8_1_exact_topk != 0
                 ? "resident final RMS + Scholar Q8_1 block-candidate exact-rescore head secondary"
                 : (q8_1_int_dot
                 ? "resident final RMS + Scholar Q8_1 int-dot head secondary"
                 : (partial_argmax
                 ? "resident final RMS + Scholar subgroup Q8 head partial-winner secondary"
                 : (vector_matvec
                        ? "resident final RMS + Scholar subgroup Q8 head secondary"
                        : (head_cache_hit
                               ? "resident final RMS + Q8 head secondary (warm head)"
                               : "resident final RMS + Q8 head secondary (cold head)"))))));
  return out;
}


bool read_q8_0_head_stage_timing(
    const Q8ResidentHeadRecordResult& record, Q8HeadStageTiming* timing,
    std::string* error) {
  constexpr std::uint32_t kHeadStageQueryCount = 4;
  if (!record.ok || !timing || record.stage_query_pool == VK_NULL_HANDLE ||
      record.stage_query_count != kHeadStageQueryCount ||
      record.timestamp_period_ns <= 0.0f || record.timestamp_valid_bits == 0) {
    if (error) *error = "resident final-head stage timing contract invalid";
    return false;
  }
  std::lock_guard<std::mutex> lock(state_mutex());
  HeadState& s = state();
  if (!s.initialized ||
      record.stage_query_pool != s.final_head_stage_query_pool) {
    if (error) *error = "resident final-head stage timing was superseded";
    return false;
  }
  std::array<std::uint64_t, kHeadStageQueryCount> ticks{};
  const auto query_result = vkGetQueryPoolResults(
      s.device, record.stage_query_pool, 0, kHeadStageQueryCount,
      sizeof(ticks), ticks.data(), sizeof(ticks[0]),
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
  if (query_result != VK_SUCCESS) {
    if (error) *error = "resident final-head stage timestamp read failed";
    return false;
  }
  const std::uint64_t mask =
      record.timestamp_valid_bits >= 64
          ? UINT64_MAX
          : ((std::uint64_t{1} << record.timestamp_valid_bits) - 1u);
  *timing = {};
  timing->ok = true;
  for (std::size_t stage = 0; stage < timing->stage_ms.size(); ++stage) {
    const std::uint64_t delta = (ticks[stage + 1] - ticks[stage]) & mask;
    timing->stage_ms[stage] =
        double(delta) * double(record.timestamp_period_ns) / 1.0e6;
    timing->total_ms += timing->stage_ms[stage];
  }
  timing->note = "final_head_norm,matvec,reduce";
  return true;
}

bool read_q8_0_rms_argmax_vulkan_record(
    const Q8ResidentHeadRecordResult& record, Q8ArgmaxBatchResult* result,
    std::string* error) {
  if (!record.ok || !result) {
    if (error) *error = "resident final-head record/read contract invalid";
    return false;
  }
  std::lock_guard<std::mutex> lock(state_mutex());
  HeadState& s = state();
  if (!s.initialized || record.winners_buffer != s.winners.buffer ||
      record.batch == 0 || record.batch > 48) {
    if (error) *error = "resident final-head record resources superseded";
    return false;
  }
  const auto* winners = static_cast<const std::uint32_t*>(s.winners.mapped);
  *result = {};
  result->ok = true;
  result->backend = "vulkan_resident";
  result->batch = record.batch;
  result->rows_done = record.rows;
  result->cols = record.width;
  result->argmax.assign(record.batch, 0);
  result->out_max.assign(record.batch, -std::numeric_limits<float>::infinity());
  for (std::uint32_t b = 0; b < record.batch; ++b) {
    std::memcpy(&result->out_max[b], &winners[b * 2], sizeof(float));
    result->argmax[b] = winners[b * 2 + 1];
  }
  result->note = "resident final RMS + tied Q8 head read after joined epoch";
  return true;
}

Q8BatchProjectionResult run_q8_0_batch_vulkan_resident(
    const WeightBind& bind, const std::string& tensor_name,
    const std::vector<const float*>& xs,
    std::vector<std::vector<float>>* outputs, std::uint64_t max_rows) {
  Q8BatchProjectionResult out;
  out.batch = xs.size();
  if (!bind.bound || !bind.map_base || !outputs || xs.empty() ||
      xs.size() > 48 || (xs.size() > 16 && (xs.size() & 3u) != 0u)) {
    out.note = "invalid H1e resident projection batch";
    return out;
  }
  const bool wide = xs.size() > 16;
  const std::uint64_t stride = wide ? ((xs.size() + 3ull) & ~3ull) : 16ull;
  const BoundTensor* tensor = find_tensor(bind, tensor_name);
  if (!tensor || tensor->type != kGgmlTypeQ8_0 || tensor->ne[0] == 0 ||
      tensor->ne[1] == 0 ||
      tensor->ne[0] % static_cast<std::uint64_t>(kQ8_0Qk) != 0) {
    out.note = "invalid Q8_0 projection tensor";
    return out;
  }
  for (const auto* x : xs) {
    if (!x) {
      out.note = "null projection input row";
      return out;
    }
  }
  const auto row_bytes = q8_row_bytes(tensor->ne[0]);
  std::uint64_t rows = tensor->ne[1];
  if (max_rows > 0 && max_rows < rows) rows = max_rows;
  const auto map_bytes = tensor_shard_map_bytes(bind, *tensor);
  const auto absolute = tensor_shard_data_base(bind, *tensor) + tensor->offset;
  if (absolute >= map_bytes || row_bytes == 0) {
    out.note = "projection tensor lies outside mapped shard";
    return out;
  }
  rows = std::min(rows, (map_bytes - absolute) / row_bytes);
  const auto nblocks = tensor->ne[0] / static_cast<std::uint64_t>(kQ8_0Qk);
  if (rows == 0 || rows > std::numeric_limits<std::uint32_t>::max() ||
      nblocks > std::numeric_limits<std::uint32_t>::max()) {
    out.note = "projection shape unsupported";
    return out;
  }
  const unsigned char* source = tensor_data_ptr(bind, *tensor);
  if (!source) {
    out.note = "projection tensor data pointer null";
    return out;
  }
  const std::uint64_t raw_weight_bytes = rows * row_bytes;
  const std::uint64_t padded_weight_bytes = (raw_weight_bytes + 3ull) & ~3ull;
  const std::uint64_t hidden_bytes = stride * tensor->ne[0] * sizeof(float);
  const std::uint64_t output_bytes = xs.size() * rows * sizeof(float);

  std::lock_guard<std::mutex> lock(state_mutex());
  HeadState& s = state();
  if (!init_state(&s)) {
    out.note = s.init_error.empty() ? "Vulkan projection init failed"
                                    : s.init_error;
    return out;
  }
  bool cache_hit = false;
  auto* resident = acquire_resident_weight(
      &s, source, raw_weight_bytes, padded_weight_bytes, map_bytes, absolute,
      &cache_hit);
  if (!resident || !make_or_grow_buffer(&s, &s.hidden, hidden_bytes) ||
      !make_or_grow_buffer(&s, &s.logits, output_bytes)) {
    out.note = "Vulkan resident projection buffer allocation failed";
    return out;
  }
  out.cold = !cache_hit;
  out.residency_hit = cache_hit;
  out.weight_upload_bytes = cache_hit ? 0 : raw_weight_bytes;

  auto* hidden = static_cast<float*>(s.hidden.mapped);
  for (std::uint64_t column = 0; column < tensor->ne[0]; ++column)
    for (std::size_t batch = 0; batch < xs.size(); ++batch)
      hidden[column * stride + batch] = xs[batch][column];

  VkDescriptorBufferInfo infos[3]{};
  infos[0] = {resident->buffer.buffer, 0, padded_weight_bytes};
  infos[1] = {s.hidden.buffer, 0, hidden_bytes};
  infos[2] = {s.logits.buffer, 0, output_bytes};
  VkWriteDescriptorSet writes[3]{};
  for (std::uint32_t i = 0; i < 3; ++i) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = s.descriptor_set;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &infos[i];
  }
  vkUpdateDescriptorSets(s.device, 3, writes, 0, nullptr);

  const std::uint32_t push[5] = {static_cast<std::uint32_t>(rows),
                                 static_cast<std::uint32_t>(nblocks),
                                 static_cast<std::uint32_t>(row_bytes),
                                 static_cast<std::uint32_t>(xs.size()),
                                 static_cast<std::uint32_t>(stride)};
  vkResetCommandBuffer(s.command, 0);
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (vkBeginCommandBuffer(s.command, &begin) != VK_SUCCESS) {
    out.note = "vkBeginCommandBuffer projection failed";
    return out;
  }
  vkCmdBindPipeline(s.command, VK_PIPELINE_BIND_POINT_COMPUTE,
                    wide ? s.wide_pipeline : s.pipeline);
  vkCmdBindDescriptorSets(s.command, VK_PIPELINE_BIND_POINT_COMPUTE,
                          s.pipeline_layout, 0, 1, &s.descriptor_set, 0, nullptr);
  vkCmdPushConstants(s.command, s.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                     0, sizeof(push), push);
  vkCmdDispatch(s.command, static_cast<std::uint32_t>(rows), 1, 1);
  if (vkEndCommandBuffer(s.command) != VK_SUCCESS) {
    out.note = "vkEndCommandBuffer projection failed";
    return out;
  }
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &s.command;
  const auto started = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> queue_lock(shared_vulkan_runtime().queue_mutex);
  if (vkQueueSubmit(s.queue, 1, &submit, VK_NULL_HANDLE) != VK_SUCCESS ||
      vkQueueWaitIdle(s.queue) != VK_SUCCESS) {
    out.note = "Vulkan projection submit/wait failed";
    return out;
  }
  const auto ended = std::chrono::steady_clock::now();

  const auto* projected = static_cast<const float*>(s.logits.mapped);
  outputs->assign(xs.size(), std::vector<float>(rows));
  for (std::size_t batch = 0; batch < xs.size(); ++batch) {
    std::copy_n(projected + batch * rows, rows, (*outputs)[batch].data());
  }
  out.ok = true;
  out.rows_done = rows;
  out.cols = tensor->ne[0];
  out.wall_ms =
      std::chrono::duration<double, std::milli>(ended - started).count();
  out.submissions = 1;
  out.waits = 1;
  std::ostringstream note;
  note << "H1e Vulkan resident Q8 projection tensor=" << tensor_name
       << " B=" << xs.size() << " stride=" << stride << " rows=" << rows
       << (cache_hit ? " warm_upload=0" : " cold_upload=1")
       << " submit=1 wait=1";
  out.note = note.str();
  return out;
}

Q8BatchProjectionResult run_q8_0_batch3_vulkan_resident_impl(
    const WeightBind& bind,
    const std::array<std::string, 3>& tensor_names,
    const std::vector<const float*>& xs,
    std::array<std::vector<std::vector<float>>, 3>* outputs,
    bool submit,
    VkCommandBuffer* command_out,
    std::array<std::uint64_t, 3>* resource_fingerprint_out,
    bool secondary, VkDescriptorSet hidden_state_set) {
  Q8BatchProjectionResult out;
  out.batch = xs.size();
  if (!bind.bound || !bind.map_base || (submit && !outputs) || xs.empty() ||
      xs.size() > 48 || (xs.size() > 16 && (xs.size() & 3u) != 0u)) {
    out.note = "invalid K4 batch3 projection";
    return out;
  }
  const bool wide = xs.size() > 16;
  const std::uint64_t stride = wide ? ((xs.size() + 3ull) & ~3ull) : 16ull;
  std::array<const BoundTensor*, 3> tensors{};
  std::array<const unsigned char*, 3> sources{};
  std::array<std::uint64_t, 3> rows{};
  std::array<std::uint64_t, 3> row_bytes{};
  std::array<std::uint64_t, 3> raw_bytes{};
  std::array<std::uint64_t, 3> padded_bytes{};
  std::array<std::uint64_t, 3> map_bytes{};
  std::array<std::uint64_t, 3> absolute{};
  std::array<std::uint32_t, 3> nblocks{};
  std::uint64_t cols = 0;
  for (std::size_t i = 0; i < 3; ++i) {
    tensors[i] = find_tensor(bind, tensor_names[i]);
    const auto* tensor = tensors[i];
    if (!tensor || tensor->type != kGgmlTypeQ8_0 || tensor->ne[0] == 0 ||
        tensor->ne[1] == 0 ||
        tensor->ne[0] % static_cast<std::uint64_t>(kQ8_0Qk) != 0 ||
        (i > 0 && tensor->ne[0] != cols)) {
      out.note = "invalid K4 batch3 Q8 tensor " + tensor_names[i];
      return out;
    }
    cols = tensor->ne[0];
    rows[i] = tensor->ne[1];
    row_bytes[i] = q8_row_bytes(cols);
    map_bytes[i] = tensor_shard_map_bytes(bind, *tensor);
    absolute[i] = tensor_shard_data_base(bind, *tensor) + tensor->offset;
    if (absolute[i] >= map_bytes[i] || row_bytes[i] == 0 ||
        rows[i] > std::numeric_limits<std::uint32_t>::max()) {
      out.note = "K4 batch3 tensor outside shard " + tensor_names[i];
      return out;
    }
    rows[i] = std::min(rows[i],
                       (map_bytes[i] - absolute[i]) / row_bytes[i]);
    const auto blocks = cols / static_cast<std::uint64_t>(kQ8_0Qk);
    if (rows[i] == 0 || blocks > std::numeric_limits<std::uint32_t>::max()) {
      out.note = "K4 batch3 projection shape unsupported";
      return out;
    }
    nblocks[i] = static_cast<std::uint32_t>(blocks);
    sources[i] = tensor_data_ptr(bind, *tensor);
    if (!sources[i]) {
      out.note = "K4 batch3 tensor pointer null";
      return out;
    }
    raw_bytes[i] = rows[i] * row_bytes[i];
    padded_bytes[i] = (raw_bytes[i] + 3ull) & ~3ull;
  }
  for (const auto* x : xs) {
    if (!x) {
      out.note = "null K4 batch3 input row";
      return out;
    }
  }

  std::lock_guard<std::mutex> lock(state_mutex());
  HeadState& s = state();
  if (!init_state(&s)) {
    out.note = s.init_error.empty() ? "K4 batch3 Vulkan init failed"
                                    : s.init_error;
    return out;
  }
  const auto align_up = [&](VkDeviceSize value) {
    const VkDeviceSize alignment = s.storage_offset_alignment;
    return ((value + alignment - 1) / alignment) * alignment;
  };
  std::array<VkDeviceSize, 3> output_offsets{};
  std::array<VkDeviceSize, 3> output_bytes{};
  VkDeviceSize total_output_bytes = 0;
  for (std::size_t i = 0; i < 3; ++i) {
    total_output_bytes = align_up(total_output_bytes);
    output_offsets[i] = total_output_bytes;
    output_bytes[i] = xs.size() * rows[i] * sizeof(float);
    total_output_bytes += output_bytes[i];
  }
  const VkDeviceSize hidden_bytes = stride * cols * sizeof(float);
  if (!make_or_grow_buffer(&s, &s.hidden, hidden_bytes) ||
      !make_or_grow_buffer(&s, &s.logits, total_output_bytes)) {
    out.note = "K4 batch3 shared buffer allocation failed";
    return out;
  }
  auto* hidden = static_cast<float*>(s.hidden.mapped);
  for (std::uint64_t column = 0; column < cols; ++column)
    for (std::size_t batch = 0; batch < xs.size(); ++batch)
      hidden[column * stride + batch] = xs[batch][column];

  std::array<VkBuffer, 3> weight_buffers{};
  for (std::size_t i = 0; i < 3; ++i) {
    bool cache_hit = false;
    auto* resident = acquire_resident_weight(
        &s, sources[i], raw_bytes[i], padded_bytes[i], map_bytes[i],
        absolute[i], &cache_hit);
    if (!resident) {
      out.note = "K4 batch3 resident weight allocation failed";
      return out;
    }
    weight_buffers[i] = resident->buffer.buffer;
    out.weight_upload_bytes += cache_hit ? 0 : raw_bytes[i];
  }
  out.cold = out.weight_upload_bytes != 0;
  out.residency_hit = out.weight_upload_bytes == 0;

  std::array<std::array<VkDescriptorBufferInfo, 3>, 3> infos{};
  std::array<std::array<VkWriteDescriptorSet, 3>, 3> writes{};
  for (std::size_t set = 0; set < 3; ++set) {
    infos[set][0] = {weight_buffers[set], 0, padded_bytes[set]};
    infos[set][1] = {s.hidden.buffer, 0, hidden_bytes};
    infos[set][2] = {s.logits.buffer, output_offsets[set], output_bytes[set]};
    for (std::uint32_t binding = 0; binding < 3; ++binding) {
      auto& write = writes[set][binding];
      write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      write.dstSet = s.batch3_descriptor_sets[set];
      write.dstBinding = binding;
      write.descriptorCount = 1;
      write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      write.pBufferInfo = &infos[set][binding];
    }
    vkUpdateDescriptorSets(s.device, 3, writes[set].data(), 0, nullptr);
  }

  const bool recorded = secondary ? s.batch3_secondary_recorded : s.batch3_recorded;
  const auto& recorded_rows = secondary ? s.batch3_secondary_rows : s.batch3_rows;
  const auto recorded_cols = secondary ? s.batch3_secondary_cols : s.batch3_cols;
  const auto recorded_batch = secondary ? s.batch3_secondary_batch : s.batch3_batch;
  const auto recorded_stride = secondary ? s.batch3_secondary_stride : s.batch3_stride;
  VkCommandBuffer command = secondary ? s.batch3_secondary_command : s.batch3_command;
  const bool shape_hit = recorded && recorded_rows == rows &&
                         recorded_cols == cols && recorded_batch == xs.size() &&
                         recorded_stride == stride;
  out.topology_reused = shape_hit;
  out.replay_reason = shape_hit ? "stable_decode_shape_hit"
                                : (recorded ? "shape_changed" : "cold_record");
  if (!shape_hit) {
    vkResetCommandBuffer(command, 0);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    if (vkBeginCommandBuffer(command, &begin) != VK_SUCCESS) {
      out.note = "vkBeginCommandBuffer batch3 failed";
      return out;
    }
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                      wide ? s.wide_pipeline : s.pipeline);
    for (std::size_t i = 0; i < 3; ++i) {
      VkDescriptorSet qkv_sets[2] = {s.batch3_descriptor_sets[i], hidden_state_set};
      vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                              s.pipeline_layout, 0, hidden_state_set ? 2u : 1u,
                              qkv_sets, 0, nullptr);
      const std::uint32_t push[5] = {
          static_cast<std::uint32_t>(rows[i]), nblocks[i],
          static_cast<std::uint32_t>(row_bytes[i]),
          static_cast<std::uint32_t>(xs.size()),
          static_cast<std::uint32_t>(stride)};
      vkCmdPushConstants(command, s.pipeline_layout,
                         VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
      vkCmdDispatch(command, static_cast<std::uint32_t>(rows[i]), 1, 1);
    }
    if (vkEndCommandBuffer(command) != VK_SUCCESS) {
      out.note = "vkEndCommandBuffer batch3 failed";
      return out;
    }
    if (secondary) {
      s.batch3_secondary_rows = rows;
      s.batch3_secondary_cols = cols;
      s.batch3_secondary_batch = xs.size();
      s.batch3_secondary_stride = stride;
      s.batch3_secondary_recorded = true;
    } else {
      s.batch3_rows = rows;
      s.batch3_cols = cols;
      s.batch3_batch = xs.size();
      s.batch3_stride = stride;
      s.batch3_recorded = true;
    }
  }
  if (command_out != nullptr) *command_out = command;
  if (resource_fingerprint_out != nullptr) {
    for (std::size_t i = 0; i < 3; ++i) {
      (*resource_fingerprint_out)[i] = q8_resource_fingerprint(
          sources[i], raw_bytes[i], map_bytes[i], absolute[i], rows[i], cols);
    }
  }
  if (!submit) {
    out.ok = true;
    out.rows_done = rows[0] + rows[1] + rows[2];
    out.cols = cols;
    out.note = "C01 Q8 Q/K/V record-only command capture";
    return out;
  }
  double epoch_wait_ms = 0.0;
  if (!shared_vulkan_runtime().submit_epoch({command},
                                             &epoch_wait_ms)) {
    out.note = "K4 batch3 submit/wait failed";
    return out;
  }

  const auto* base = static_cast<const unsigned char*>(s.logits.mapped);
  for (std::size_t i = 0; i < 3; ++i) {
    (*outputs)[i].assign(xs.size(), std::vector<float>(rows[i]));
    const auto* projected =
        reinterpret_cast<const float*>(base + output_offsets[i]);
    for (std::size_t batch = 0; batch < xs.size(); ++batch)
      std::copy_n(projected + batch * rows[i], rows[i],
                  (*outputs)[i][batch].data());
  }
  out.ok = true;
  out.rows_done = rows[0] + rows[1] + rows[2];
  out.cols = cols;
  out.wall_ms = epoch_wait_ms;
  out.submissions = 1;
  out.waits = 1;
  out.note = "K4b stable-decode QKV replay dispatch=3 submit=1 wait=1 " +
             out.replay_reason;
  return out;
}

Q8BatchProjectionResult run_q8_0_batch3_vulkan_resident(
    const WeightBind& bind,
    const std::array<std::string, 3>& tensor_names,
    const std::vector<const float*>& xs,
    std::array<std::vector<std::vector<float>>, 3>* outputs) {
  return run_q8_0_batch3_vulkan_resident_impl(
      bind, tensor_names, xs, outputs, true, nullptr, nullptr, false, VK_NULL_HANDLE);
}

Q8Batch3RecordResult record_q8_0_batch3_vulkan_resident(
    const WeightBind& bind,
    const std::array<std::string, 3>& tensor_names,
    const std::vector<const float*>& xs, VkDescriptorSet hidden_state_set) {
  Q8Batch3RecordResult result;
  result.batch = xs.size();
  VkCommandBuffer command = VK_NULL_HANDLE;
  std::array<std::uint64_t, 3> fingerprints{};
  const auto projection = run_q8_0_batch3_vulkan_resident_impl(
      bind, tensor_names, xs, nullptr, false, &command, &fingerprints, false, hidden_state_set);
  result.ok = projection.ok;
  result.batch = projection.batch;
  result.cols = projection.cols;
  result.command = command;
  result.resource_fingerprint = fingerprints;
  result.note = projection.note;
  return result;
}

Q8Batch3RecordResult record_q8_0_batch3_vulkan_resident_secondary(
    const WeightBind& bind,
    const std::array<std::string, 3>& tensor_names,
    const std::vector<const float*>& xs, VkDescriptorSet hidden_state_set) {
  Q8Batch3RecordResult result;
  result.batch = xs.size();
  VkCommandBuffer command = VK_NULL_HANDLE;
  std::array<std::uint64_t, 3> fingerprints{};
  const auto projection = run_q8_0_batch3_vulkan_resident_impl(
      bind, tensor_names, xs, nullptr, false, &command, &fingerprints, true, hidden_state_set);
  result.ok = projection.ok;
  result.batch = projection.batch;
  result.cols = projection.cols;
  result.command = command;
  result.resource_fingerprint = fingerprints;
  result.note = "C04 Q8 Q/K/V secondary command: " + projection.note;
  return result;
}

}  // namespace kps::keel

#else

namespace kps::keel {
Q8ArgmaxBatchResult run_q8_0_argmax_batch_vulkan_resident(
    const WeightBind&, const std::string&, const std::vector<const float*>& xs,
    std::uint64_t) {
  Q8ArgmaxBatchResult out;
  out.backend = "vulkan_resident";
  out.batch = xs.size();
  out.note = "H1d Vulkan resident Q8 head not built (KPS_HAS_VULKAN=0)";
  return out;
}
Q8BatchProjectionResult run_q8_0_batch_vulkan_resident(
    const WeightBind&, const std::string&, const std::vector<const float*>& xs,
    std::vector<std::vector<float>>*, std::uint64_t) {
  Q8BatchProjectionResult out;
  out.batch = xs.size();
  out.note = "H1e Vulkan resident Q8 projection not built (KPS_HAS_VULKAN=0)";
  return out;
}
Q8BatchProjectionResult run_q8_0_batch3_vulkan_resident(
    const WeightBind&, const std::array<std::string, 3>&,
    const std::vector<const float*>& xs,
    std::array<std::vector<std::vector<float>>, 3>*) {
  Q8BatchProjectionResult out;
  out.batch = xs.size();
  out.note = "K4 batch3 Vulkan projection not built (KPS_HAS_VULKAN=0)";
  return out;
}
}  // namespace kps::keel

#endif
