// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Vulkan Compute Runtime Implementation for Gemma-4.

#include "kps/keel/gemma4_vulkan_runtime.hpp"

#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN

#include "kps/keel/muse_fitq2_kernels.hpp"
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace kps::keel::gemma4_vulkan {
namespace {

#include "gemma4_gemv_q8.inc"
#include "gemma4_gemv_fitq2.inc"
#include "gemma4_fitq2_grouped.inc"
#include "gemma4_fitq2_prepare_f16.inc"
#include "gemma4_fitq2_wmma.inc"
#include "gemma4_gemm_bf16.inc"
#include "gemma4_gemm_bf16_tiled.inc"
#include "gemma4_gemm_bf16_wmma.inc"
#include "gemma4_gemm_f16_wmma_m32.inc"
#include "gemma4_gemm_f16_wmma_n32.inc"
#include "gemma4_gemm_f16_wmma_m32n16.inc"
#include "gemma4_gemm_f16_tiles.inc"
#include "gemma4_tile_f16.inc"
#include "gemma4_rmsnorm.inc"
#include "gemma4_rope.inc"
#include "gemma4_attn.inc"
#include "gemma4_attn_rows.inc"
#include "gemma4_attn_tail.inc"
#include "gemma4_geglu_clip.inc"
#include "gemma4_vision_attn.inc"
#include "gemma4_kv_write.inc"
#include "gemma4_layout_ops.inc"
#include "gemma4_engram_gate.inc"
#include "gemma4_engram_v3_gate_sconv.inc"

constexpr uint64_t kDefaultMaxVramBudget = 4500000000ULL;  // < 4.50 GB strict ceiling
constexpr uint32_t kMaxDescriptorSetsPerBatch = 4096u;

template <typename T>
T vk_struct(VkStructureType st) noexcept {
  T s{};
  s.sType = st;
  return s;
}

uint32_t find_memory_type(VkPhysicalDevice phys,
                          uint32_t type_bits,
                          VkMemoryPropertyFlags required,
                          VkMemoryPropertyFlags unwanted = 0) {
  VkPhysicalDeviceMemoryProperties props{};
  vkGetPhysicalDeviceMemoryProperties(phys, &props);
  for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
    if ((type_bits & (1u << i)) != 0u &&
        (props.memoryTypes[i].propertyFlags & (required | unwanted)) == required) {
      return i;
    }
  }
  return std::numeric_limits<uint32_t>::max();
}

struct PipelineBundle {
  VkShaderModule shader{VK_NULL_HANDLE};
  VkDescriptorSetLayout dsl{VK_NULL_HANDLE};
  VkPipelineLayout layout{VK_NULL_HANDLE};
  VkPipeline pipeline{VK_NULL_HANDLE};
};

void destroy_pipeline(VkDevice dev, PipelineBundle& b) noexcept {
  if (!dev) return;
  if (b.pipeline != VK_NULL_HANDLE) vkDestroyPipeline(dev, b.pipeline, nullptr);
  if (b.layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, b.layout, nullptr);
  if (b.dsl != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev, b.dsl, nullptr);
  if (b.shader != VK_NULL_HANDLE) vkDestroyShaderModule(dev, b.shader, nullptr);
  b = {};
}

bool create_compute_pipeline(VkDevice dev,
                             const uint32_t* spv_words,
                             size_t spv_byte_size,
                             uint32_t num_storage_bindings,
                             uint32_t push_constant_bytes,
                             PipelineBundle& out,
                             std::string& err,
                             uint32_t required_subgroup_size = 0u) {
  if (!spv_words || spv_byte_size < 20 || (spv_byte_size % 4u) != 0u ||
      spv_words[0] != 0x07230203u) {
    err = "Gemma4VulkanRuntime: invalid SPIR-V module";
    return false;
  }

  auto smci = vk_struct<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
  smci.codeSize = spv_byte_size;
  smci.pCode = spv_words;
  if (vkCreateShaderModule(dev, &smci, nullptr, &out.shader) != VK_SUCCESS) {
    err = "Gemma4VulkanRuntime: vkCreateShaderModule failed";
    return false;
  }

  std::vector<VkDescriptorSetLayoutBinding> bindings(num_storage_bindings);
  for (uint32_t i = 0; i < num_storage_bindings; ++i) {
    bindings[i].binding = i;
    bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  auto dsl_ci = vk_struct<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
  dsl_ci.bindingCount = num_storage_bindings;
  dsl_ci.pBindings = bindings.data();
  if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &out.dsl) != VK_SUCCESS) {
    destroy_pipeline(dev, out);
    err = "Gemma4VulkanRuntime: vkCreateDescriptorSetLayout failed";
    return false;
  }

  VkPushConstantRange pcr{};
  pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  pcr.offset = 0;
  pcr.size = push_constant_bytes;

  auto pl_ci = vk_struct<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
  pl_ci.setLayoutCount = 1;
  pl_ci.pSetLayouts = &out.dsl;
  if (push_constant_bytes > 0) {
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &pcr;
  }
  if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &out.layout) != VK_SUCCESS) {
    destroy_pipeline(dev, out);
    err = "Gemma4VulkanRuntime: vkCreatePipelineLayout failed";
    return false;
  }

  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_sg{};
  auto cp_ci = vk_struct<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
  cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cp_ci.stage.module = out.shader;
  cp_ci.stage.pName = "main";
  if (required_subgroup_size > 0u) {
    req_sg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    req_sg.requiredSubgroupSize = required_subgroup_size;
    cp_ci.stage.pNext = &req_sg;
  }
  cp_ci.layout = out.layout;
  if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cp_ci, nullptr, &out.pipeline) !=
      VK_SUCCESS) {
    destroy_pipeline(dev, out);
    err = "Gemma4VulkanRuntime: vkCreateComputePipelines failed";
    return false;
  }
  return true;
}

}  // namespace

struct Gemma4VulkanRuntime::Impl {
  std::mutex mu;
  // Buffers come and go while a batch runs: `mu` is held until its fence signals, this is not.
  std::mutex alloc_mu;
  bool initialized{false};
  VulkanDeviceInfo info{};
  uint64_t max_vram_budget{kDefaultMaxVramBudget};

  VkInstance instance{VK_NULL_HANDLE};
  VkPhysicalDevice physical{VK_NULL_HANDLE};
  VkDevice device{VK_NULL_HANDLE};
  VkQueue queue{VK_NULL_HANDLE};
  uint32_t queue_family{0};

  VkCommandPool cmd_pool{VK_NULL_HANDLE};
  VkCommandBuffer cmd_buf{VK_NULL_HANDLE};
  VkFence fence{VK_NULL_HANDLE};
  VkDescriptorPool desc_pool{VK_NULL_HANDLE};
  bool in_batch{false};
  bool auto_barrier{true};

  // Dummy 256-byte zero buffer for optional bindings (bias / unscaled weight)
  VulkanBuffer dummy_zero{};
  // Reusable staging buffer for device-local H2D / D2H transfers
  VulkanBuffer staging{};
  // Host side of the copies recorded inside a batch. A buffer that grew is kept until the batch ends.
  struct BatchHost {
    VulkanBuffer buf{};
    uint64_t used{0};
  };
  struct PendingRead {
    void* dst{nullptr};
    const uint8_t* src{nullptr};
    uint64_t bytes{0};
  };
  BatchHost batch_up{};
  BatchHost batch_down{};
  std::vector<VulkanBuffer> batch_retired;
  std::vector<PendingRead> batch_reads;
  VulkanBuffer fitq2_rotated_input{};

  PipelineBundle gemv_q8{};
  PipelineBundle gemv_fitq2{};
  PipelineBundle fitq2_grouped{};
  PipelineBundle fitq2_prepare_f16{};
  PipelineBundle fitq2_wmma{};
  uint32_t wmma_subgroup_size{0};
  PipelineBundle gemm_bf16{};
  PipelineBundle gemm_bf16_tiled{};
  PipelineBundle gemm_bf16_wmma{};
  PipelineBundle gemm_f16_wmma_m32{};
  PipelineBundle gemm_f16_wmma_n32{};
  PipelineBundle gemm_f16_wmma_m32n16{};
  bool has_coop_mat{false};
  PipelineBundle tile_f16{};
  PipelineBundle gemm_f16_tiles{};
  bool has_f16_tiles{false};
  // The tiles of the last product's input, and whose they are within the open batch.
  VulkanBuffer x_tiles{};
  struct TiledInput {
    void* handle{nullptr};
    uint64_t offset{0};
    uint32_t cols{0}, batch{0};
    bool operator==(const TiledInput&) const = default;
  } x_tiled{};
  PipelineBundle rmsnorm{};
  PipelineBundle rope{};
  PipelineBundle attn{};
  PipelineBundle attn_rows{};
  PipelineBundle attn_tail{};
  PipelineBundle elementwise{};
  PipelineBundle vision_attn{};
  PipelineBundle kv_write{};
  PipelineBundle layout_ops{};
  PipelineBundle engram_gate{};
  PipelineBundle engram_v3_gate{};

  bool ensure_staging(uint64_t need, std::string& err) {
    if (staging.valid() && staging.size >= need) return true;
    free_buffer_locked(staging);
    return alloc_buffer_locked(std::max<uint64_t>(need, 4096u), true, staging, err);
  }

  // What the host does with memory it sees. `Upload` is plain host memory: on a card without a
  // resizable BAR the part of its own memory that the host can reach is small. `Read` is cached.
  enum class HostUse { Any, Upload, Read };
  bool alloc_buffer_locked(uint64_t bytes,
                           bool host_visible,
                           VulkanBuffer& out,
                           std::string& err,
                           HostUse use = HostUse::Any) {
    std::lock_guard<std::mutex> alloc_lock(alloc_mu);
    out = {};
    if (bytes == 0) {
      err = "Gemma4VulkanRuntime: zero-byte buffer allocation refused";
      return false;
    }
    const uint64_t aligned = (bytes + 4095ull) & ~4095ull;
    if (info.active_allocated_bytes + aligned > max_vram_budget) {
      err = "Gemma4VulkanRuntime: VRAM budget exceeded (" +
            std::to_string(info.active_allocated_bytes + aligned) + " > " +
            std::to_string(max_vram_budget) + ")";
      return false;
    }

    auto bci = vk_struct<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
    bci.size = aligned;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(device, &bci, nullptr, &buf) != VK_SUCCESS) {
      err = "Gemma4VulkanRuntime: vkCreateBuffer failed";
      return false;
    }

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, buf, &req);

    uint32_t mem_idx = std::numeric_limits<uint32_t>::max();
    bool is_host_vis = false;
    bool is_dev_local = false;
    if (host_visible) {
      const VkMemoryPropertyFlags host_req =
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      if (use == HostUse::Read) {
        mem_idx = find_memory_type(physical, req.memoryTypeBits,
                                   host_req | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
      } else if (use == HostUse::Upload) {
        mem_idx = find_memory_type(physical, req.memoryTypeBits, host_req,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      }
      const bool special = mem_idx != std::numeric_limits<uint32_t>::max();
      if (!special) {
        mem_idx = find_memory_type(physical, req.memoryTypeBits,
                                   host_req | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      }
      if (mem_idx != std::numeric_limits<uint32_t>::max()) {
        is_host_vis = true;
        is_dev_local = !special;
      } else {
        mem_idx = find_memory_type(physical, req.memoryTypeBits, host_req);
        if (mem_idx != std::numeric_limits<uint32_t>::max()) {
          is_host_vis = true;
        }
      }
    } else {
      mem_idx = find_memory_type(physical, req.memoryTypeBits,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      if (mem_idx != std::numeric_limits<uint32_t>::max()) {
        is_dev_local = true;
      } else {
        mem_idx = find_memory_type(
            physical, req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mem_idx != std::numeric_limits<uint32_t>::max()) {
          is_host_vis = true;
        }
      }
    }

    if (mem_idx == std::numeric_limits<uint32_t>::max()) {
      vkDestroyBuffer(device, buf, nullptr);
      err = "Gemma4VulkanRuntime: no compatible Vulkan memory type";
      return false;
    }

    auto mai = vk_struct<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_idx;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(device, &mai, nullptr, &mem) != VK_SUCCESS) {
      vkDestroyBuffer(device, buf, nullptr);
      err = "Gemma4VulkanRuntime: vkAllocateMemory failed";
      return false;
    }
    if (vkBindBufferMemory(device, buf, mem, 0) != VK_SUCCESS) {
      vkFreeMemory(device, mem, nullptr);
      vkDestroyBuffer(device, buf, nullptr);
      err = "Gemma4VulkanRuntime: vkBindBufferMemory failed";
      return false;
    }

    void* mapped = nullptr;
    if (is_host_vis) {
      if (vkMapMemory(device, mem, 0, aligned, 0, &mapped) != VK_SUCCESS) {
        vkFreeMemory(device, mem, nullptr);
        vkDestroyBuffer(device, buf, nullptr);
        err = "Gemma4VulkanRuntime: vkMapMemory failed";
        return false;
      }
    }

    out.handle = reinterpret_cast<void*>(buf);
    out.memory = reinterpret_cast<void*>(mem);
    out.mapped = mapped;
    out.size = aligned;
    out.offset = 0;
    out.host_visible = is_host_vis;
    out.device_local = is_dev_local;
    info.active_allocated_bytes += aligned;
    return true;
  }

  void free_buffer_locked(VulkanBuffer& buf) noexcept {
    std::lock_guard<std::mutex> alloc_lock(alloc_mu);
    if (!device) {
      buf = {};
      return;
    }
    auto vk_buf = reinterpret_cast<VkBuffer>(buf.handle);
    auto vk_mem = reinterpret_cast<VkDeviceMemory>(buf.memory);
    if (buf.mapped && vk_mem != VK_NULL_HANDLE) {
      vkUnmapMemory(device, vk_mem);
    }
    if (vk_buf != VK_NULL_HANDLE) {
      vkDestroyBuffer(device, vk_buf, nullptr);
    }
    if (vk_mem != VK_NULL_HANDLE) {
      vkFreeMemory(device, vk_mem, nullptr);
    }
    if (info.active_allocated_bytes >= buf.size) {
      info.active_allocated_bytes -= buf.size;
    }
    buf = {};
  }

  bool submit_copy(VkBuffer src,
                   VkDeviceSize src_off,
                   VkBuffer dst,
                   VkDeviceSize dst_off,
                   VkDeviceSize bytes,
                   std::string& err) {
    if (in_batch) {
      err = "Gemma4VulkanRuntime: copy called inside active compute batch";
      return false;
    }
    if (vkResetCommandBuffer(cmd_buf, 0) != VK_SUCCESS) {
      err = "Gemma4VulkanRuntime: vkResetCommandBuffer failed";
      return false;
    }
    auto bi = vk_struct<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_buf, &bi) != VK_SUCCESS) {
      err = "Gemma4VulkanRuntime: vkBeginCommandBuffer failed";
      return false;
    }
    VkBufferCopy region{src_off, dst_off, bytes};
    vkCmdCopyBuffer(cmd_buf, src, dst, 1, &region);
    if (vkEndCommandBuffer(cmd_buf) != VK_SUCCESS) {
      err = "Gemma4VulkanRuntime: vkEndCommandBuffer failed";
      return false;
    }
    vkResetFences(device, 1, &fence);
    auto si = vk_struct<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_buf;
    if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) {
      err = "Gemma4VulkanRuntime: vkQueueSubmit failed";
      return false;
    }
    if (vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
      err = "Gemma4VulkanRuntime: vkWaitForFences failed";
      return false;
    }
    return true;
  }

  // Room for `bytes` more in a batch's host buffer; `at` is where they go.
  bool batch_host_room(BatchHost& host, uint64_t bytes, HostUse use, uint64_t& at, std::string& err) {
    const uint64_t start = (host.used + 63ull) & ~63ull;
    if (!host.buf.valid() || start + bytes > host.buf.size) {
      VulkanBuffer grown{};
      const uint64_t want = std::max<uint64_t>({bytes, 2u * host.buf.size, 1ull << 20u});
      if (!alloc_buffer_locked(want, true, grown, err, use)) return false;
      if (host.buf.valid()) batch_retired.push_back(host.buf);
      host.buf = grown;
      host.used = bytes;
      at = 0u;
      return true;
    }
    at = start;
    host.used = start + bytes;
    return true;
  }

  // y = x * w^T over 16x16 tiles. The tiles of x live in one buffer of the runtime, so they are
  // made anew for each input, and always fully written before the product reads them.
  bool gemm_tiles(const VulkanBuffer& w, const VulkanBuffer& x, const VulkanBuffer& y, uint32_t rows,
                  uint32_t cols, uint32_t batch, uint32_t out_stride, bool same_input, std::string& err) {
    if (!has_f16_tiles || rows % 16u != 0u || cols % 16u != 0u) {
      err = "Gemma4VulkanRuntime: no tiled product for these sizes on this device";
      return false;
    }
    const TiledInput key{x.handle, x.offset, cols, batch};
    if (!in_batch || !same_input || !(x_tiled == key)) {
      const uint64_t need = static_cast<uint64_t>((batch + 15u) / 16u * 16u) * cols * sizeof(uint16_t);
      if (!x_tiles.valid() || x_tiles.size < need) {
        VulkanBuffer grown{};
        if (!alloc_buffer_locked(need, false, grown, err)) return false;
        if (x_tiles.valid()) {
          if (in_batch) batch_retired.push_back(x_tiles);
          else free_buffer_locked(x_tiles);
        }
        x_tiles = grown;
      }
      struct Push { uint32_t cols, batch; } pc{cols, batch};
      // A product recorded without a barrier behind it may still read the old tiles.
      if (in_batch && !auto_barrier) compute_barrier();
      const bool barrier_before = auto_barrier;
      auto_barrier = true;
      const bool ok = record_and_maybe_submit(tile_f16, {&x, &x_tiles}, &pc, sizeof(pc), cols / 16u,
                                              (batch + 15u) / 16u, 1u, err);
      auto_barrier = barrier_before;
      if (!ok) return false;
      x_tiled = key;
    }
    struct Push { uint32_t rows, cols, batch, out_stride; } pc{rows, cols, batch, out_stride};
    return record_and_maybe_submit(gemm_f16_tiles, {&w, &x_tiles, &y}, &pc, sizeof(pc),
                                   (batch + 31u) / 32u, (rows + 31u) / 32u, 1u, err);
  }

  // Record a copy, ordered against the dispatches and copies around it.
  void record_copy(VkBuffer src, VkBuffer dst, const std::vector<VkBufferCopy>& regions,
                   bool to_host) {
    constexpr VkPipelineStageFlags kWork =
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    auto before = vk_struct<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
    before.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd_buf, kWork, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before, 0, nullptr,
                         0, nullptr);
    vkCmdCopyBuffer(cmd_buf, src, dst, static_cast<uint32_t>(regions.size()), regions.data());
    // What follows waits for a read-back too: the next dispatch may overwrite what it copies from.
    auto after = vk_struct<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
    after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                          VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                          (to_host ? VK_ACCESS_HOST_READ_BIT : 0u);
    vkCmdPipelineBarrier(cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         to_host ? (kWork | VK_PIPELINE_STAGE_HOST_BIT) : kWork, 0, 1, &after, 0,
                         nullptr, 0, nullptr);
  }

  void finish_batch_copies(bool ok) {
    if (ok) {
      for (const auto& r : batch_reads) std::memcpy(r.dst, r.src, r.bytes);
    }
    batch_reads.clear();
    for (auto& old : batch_retired) free_buffer_locked(old);
    batch_retired.clear();
    batch_up.used = 0u;
    batch_down.used = 0u;
  }

  // Everything dispatched so far is finished and visible to what follows.
  void compute_barrier() const {
    auto mb = vk_struct<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  }

  bool record_and_maybe_submit(const PipelineBundle& pipe,
                               const std::vector<const VulkanBuffer*>& buffers,
                               const void* push_data,
                               uint32_t push_bytes,
                               uint32_t gx,
                               uint32_t gy,
                               uint32_t gz,
                               std::string& err) {
    if (!initialized) {
      err = "Gemma4VulkanRuntime: runtime not initialized";
      return false;
    }
    const bool single_shot = !in_batch;
    if (single_shot) {
      if (vkResetDescriptorPool(device, desc_pool, 0) != VK_SUCCESS ||
          vkResetCommandBuffer(cmd_buf, 0) != VK_SUCCESS) {
        err = "Gemma4VulkanRuntime: reset failed";
        return false;
      }
      auto bi = vk_struct<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
      bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
      if (vkBeginCommandBuffer(cmd_buf, &bi) != VK_SUCCESS) {
        err = "Gemma4VulkanRuntime: vkBeginCommandBuffer failed";
        return false;
      }
    }

    auto dsai = vk_struct<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
    dsai.descriptorPool = desc_pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &pipe.dsl;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(device, &dsai, &ds) != VK_SUCCESS) {
      err = "Gemma4VulkanRuntime: vkAllocateDescriptorSets failed (batch descriptor pool exhausted)";
      return false;
    }

    std::vector<VkDescriptorBufferInfo> dbis(buffers.size());
    std::vector<VkWriteDescriptorSet> writes(buffers.size());
    for (size_t i = 0; i < buffers.size(); ++i) {
      const VulkanBuffer* b = buffers[i] ? buffers[i] : &dummy_zero;
      dbis[i].buffer = reinterpret_cast<VkBuffer>(b->handle);
      dbis[i].offset = b->offset;
      dbis[i].range = VK_WHOLE_SIZE;

      writes[i] = vk_struct<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
      writes[i].dstSet = ds;
      writes[i].dstBinding = static_cast<uint32_t>(i);
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &dbis[i];
    }
    vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

    vkCmdBindPipeline(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
    vkCmdBindDescriptorSets(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0,
                            nullptr);
    if (push_data && push_bytes > 0) {
      vkCmdPushConstants(cmd_buf, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes,
                         push_data);
    }
    vkCmdDispatch(cmd_buf, gx, gy, gz);

    if (in_batch) {
      if (auto_barrier) compute_barrier();
      return true;
    }

    if (vkEndCommandBuffer(cmd_buf) != VK_SUCCESS) {
      err = "Gemma4VulkanRuntime: vkEndCommandBuffer failed";
      return false;
    }
    vkResetFences(device, 1, &fence);
    auto si = vk_struct<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_buf;
    if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) {
      err = "Gemma4VulkanRuntime: vkQueueSubmit failed";
      return false;
    }
    if (vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
      err = "Gemma4VulkanRuntime: vkWaitForFences failed";
      return false;
    }
    return true;
  }

  void shutdown_locked() noexcept {
    if (device != VK_NULL_HANDLE) {
      vkDeviceWaitIdle(device);
      free_buffer_locked(staging);
      finish_batch_copies(false);
      free_buffer_locked(batch_up.buf);
      free_buffer_locked(batch_down.buf);
      free_buffer_locked(dummy_zero);
      free_buffer_locked(fitq2_rotated_input);
      destroy_pipeline(device, gemv_q8);
      destroy_pipeline(device, gemv_fitq2);
      destroy_pipeline(device, fitq2_grouped);
      destroy_pipeline(device, fitq2_prepare_f16);
      destroy_pipeline(device, fitq2_wmma);
      destroy_pipeline(device, gemm_bf16);
      destroy_pipeline(device, gemm_bf16_tiled);
      destroy_pipeline(device, gemm_bf16_wmma);
      destroy_pipeline(device, gemm_f16_wmma_m32);
      destroy_pipeline(device, gemm_f16_wmma_n32);
      destroy_pipeline(device, gemm_f16_wmma_m32n16);
      has_coop_mat = false;
      destroy_pipeline(device, tile_f16);
      destroy_pipeline(device, gemm_f16_tiles);
      has_f16_tiles = false;
      free_buffer_locked(x_tiles);
      x_tiled = {};
      destroy_pipeline(device, rmsnorm);
      destroy_pipeline(device, rope);
      destroy_pipeline(device, attn);
      destroy_pipeline(device, attn_rows);
      destroy_pipeline(device, attn_tail);
      destroy_pipeline(device, elementwise);
      destroy_pipeline(device, vision_attn);
      destroy_pipeline(device, kv_write);
      destroy_pipeline(device, layout_ops);
      destroy_pipeline(device, engram_gate);
      destroy_pipeline(device, engram_v3_gate);
      if (desc_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device, desc_pool, nullptr);
        desc_pool = VK_NULL_HANDLE;
      }
      if (fence != VK_NULL_HANDLE) {
        vkDestroyFence(device, fence, nullptr);
        fence = VK_NULL_HANDLE;
      }
      if (cmd_pool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(device, cmd_pool, nullptr);
        cmd_pool = VK_NULL_HANDLE;
        cmd_buf = VK_NULL_HANDLE;
      }
      vkDestroyDevice(device, nullptr);
      device = VK_NULL_HANDLE;
    }
    if (instance != VK_NULL_HANDLE) {
      vkDestroyInstance(instance, nullptr);
      instance = VK_NULL_HANDLE;
    }
    initialized = false;
    in_batch = false;
  }
};

Gemma4VulkanRuntime::Gemma4VulkanRuntime() : impl_(std::make_unique<Impl>()) {}
Gemma4VulkanRuntime::~Gemma4VulkanRuntime() { shutdown(); }

bool Gemma4VulkanRuntime::init(int device_ordinal, std::string& err) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (impl_->initialized) return true;

  auto app = vk_struct<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
  app.pApplicationName = "annul-gemma4";
  app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
  app.pEngineName = "kps-keel";
  app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
  uint32_t inst_api = VK_API_VERSION_1_2;
  if (auto enum_ver = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
          vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion"))) {
    uint32_t supported = VK_API_VERSION_1_2;
    if (enum_ver(&supported) == VK_SUCCESS && supported >= VK_API_VERSION_1_3) {
      inst_api = VK_API_VERSION_1_3;
    }
  }
  app.apiVersion = inst_api;

  auto ici = vk_struct<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
  ici.pApplicationInfo = &app;
#if defined(__APPLE__)
  const char* exts[] = {"VK_KHR_portability_enumeration"};
  ici.flags = 0x00000001u;  // VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
  ici.enabledExtensionCount = 1;
  ici.ppEnabledExtensionNames = exts;
#endif
  if (vkCreateInstance(&ici, nullptr, &impl_->instance) != VK_SUCCESS) {
    err = "Gemma4VulkanRuntime: vkCreateInstance failed";
    return false;
  }

  uint32_t dev_count = 0;
  vkEnumeratePhysicalDevices(impl_->instance, &dev_count, nullptr);
  if (dev_count == 0) {
    err = "Gemma4VulkanRuntime: no Vulkan physical devices found";
    impl_->shutdown_locked();
    return false;
  }
  std::vector<VkPhysicalDevice> phys_devs(dev_count);
  vkEnumeratePhysicalDevices(impl_->instance, &dev_count, phys_devs.data());

  if (device_ordinal < 0 || static_cast<uint32_t>(device_ordinal) >= dev_count) {
    err = "Gemma4VulkanRuntime: invalid device_ordinal " + std::to_string(device_ordinal) +
          " (available physical devices: " + std::to_string(dev_count) + ")";
    impl_->shutdown_locked();
    return false;
  }

  // Prefer discrete GPU when device_ordinal == 0, unless explicit index given.
  uint32_t chosen = static_cast<uint32_t>(device_ordinal);
  if (device_ordinal == 0) {
    for (uint32_t i = 0; i < dev_count; ++i) {
      VkPhysicalDeviceProperties props{};
      vkGetPhysicalDeviceProperties(phys_devs[i], &props);
      if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
        chosen = i;
        break;
      }
    }
  }
  impl_->physical = phys_devs[chosen];

  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(impl_->physical, &props);
  impl_->info.device_name = props.deviceName;
  impl_->info.vendor_id = props.vendorID;
  impl_->info.device_id = props.deviceID;
  impl_->info.is_discrete = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);

  VkPhysicalDeviceMemoryProperties mem_props{};
  vkGetPhysicalDeviceMemoryProperties(impl_->physical, &mem_props);
  uint64_t dev_vram = 0;
  for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
    if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
      dev_vram += mem_props.memoryHeaps[i].size;
    }
  }
  impl_->info.total_vram_bytes = dev_vram;

  uint32_t qf_count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(impl_->physical, &qf_count, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(qf_count);
  vkGetPhysicalDeviceQueueFamilyProperties(impl_->physical, &qf_count, qfs.data());
  bool found_q = false;
  for (uint32_t i = 0; i < qf_count; ++i) {
    if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
      impl_->queue_family = i;
      found_q = true;
      break;
    }
  }
  if (!found_q) {
    err = "Gemma4VulkanRuntime: no compute-capable Vulkan queue family";
    impl_->shutdown_locked();
    return false;
  }

  // Probe optional VK_KHR_cooperative_matrix (16x16x16 FP16->FP32 WMMA) support.
  bool enable_coop_mat = false;
  bool enable_sg_size_ctrl = false;
  uint32_t wmma_req_sg_size = 0u;
  std::vector<const char*> dev_exts;
  if (props.apiVersion >= VK_API_VERSION_1_3 && inst_api >= VK_API_VERSION_1_3) {
    uint32_t ec = 0;
    vkEnumerateDeviceExtensionProperties(impl_->physical, nullptr, &ec, nullptr);
    std::vector<VkExtensionProperties> exts(ec);
    vkEnumerateDeviceExtensionProperties(impl_->physical, nullptr, &ec, exts.data());
    auto has_ext = [&](const char* name) {
      for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) return true;
      }
      return false;
    };
    const bool has_cm = has_ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    const bool has_f16 = has_ext(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
    if (has_cm && has_f16) {
      auto fn_cm = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
          vkGetInstanceProcAddr(impl_->instance,
                                "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
      bool supports_16x16x16_f16_f32 = false;
      if (fn_cm) {
        uint32_t mc = 0;
        if (fn_cm(impl_->physical, &mc, nullptr) == VK_SUCCESS && mc > 0) {
          std::vector<VkCooperativeMatrixPropertiesKHR> mp(mc);
          for (auto& m : mp) {
            m = vk_struct<VkCooperativeMatrixPropertiesKHR>(
                VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR);
          }
          if (fn_cm(impl_->physical, &mc, mp.data()) == VK_SUCCESS) {
            for (const auto& m : mp) {
              if (m.MSize == 16u && m.NSize == 16u && m.KSize == 16u &&
                  m.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                  m.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                  m.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                  m.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                  m.scope == VK_SCOPE_SUBGROUP_KHR) {
                supports_16x16x16_f16_f32 = true;
                break;
              }
            }
          }
        }
      }
      if (supports_16x16x16_f16_f32) {
        auto sg_props = vk_struct<VkPhysicalDeviceSubgroupSizeControlProperties>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES);
        auto sg_basic = vk_struct<VkPhysicalDeviceSubgroupProperties>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES);
        sg_basic.pNext = &sg_props;
        auto props2 = vk_struct<VkPhysicalDeviceProperties2>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
        props2.pNext = &sg_basic;
        vkGetPhysicalDeviceProperties2(impl_->physical, &props2);

        const bool can_req_32 =
            (sg_props.minSubgroupSize <= 32u && sg_props.maxSubgroupSize >= 32u &&
             (sg_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u);
        auto q_vk11_feat = vk_struct<VkPhysicalDeviceVulkan11Features>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
        auto q_feats2 = vk_struct<VkPhysicalDeviceFeatures2>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
        q_feats2.pNext = &q_vk11_feat;
        vkGetPhysicalDeviceFeatures2(impl_->physical, &q_feats2);
        if (q_vk11_feat.storageBuffer16BitAccess == VK_TRUE &&
            (sg_basic.subgroupSize == 32u || can_req_32)) {
          enable_coop_mat = true;
          dev_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
          if (can_req_32) {
            enable_sg_size_ctrl = true;
            wmma_req_sg_size = 32u;
          }
        }
      }
    }
  }

  auto cm_feat = vk_struct<VkPhysicalDeviceCooperativeMatrixFeaturesKHR>(
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR);
  cm_feat.cooperativeMatrix = VK_TRUE;
  auto vk11_feat = vk_struct<VkPhysicalDeviceVulkan11Features>(
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
  vk11_feat.storageBuffer16BitAccess = VK_TRUE;
  vk11_feat.pNext = &cm_feat;
  auto vk12_feat = vk_struct<VkPhysicalDeviceVulkan12Features>(
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
  vk12_feat.shaderFloat16 = VK_TRUE;
  vk12_feat.vulkanMemoryModel = VK_TRUE;
  vk12_feat.vulkanMemoryModelDeviceScope = VK_TRUE;
  vk12_feat.pNext = &vk11_feat;
  auto vk13_feat = vk_struct<VkPhysicalDeviceVulkan13Features>(
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
  vk13_feat.subgroupSizeControl = enable_sg_size_ctrl ? VK_TRUE : VK_FALSE;
  vk13_feat.pNext = &vk12_feat;

  float q_prio = 1.0f;
  auto dqci = vk_struct<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
  dqci.queueFamilyIndex = impl_->queue_family;
  dqci.queueCount = 1;
  dqci.pQueuePriorities = &q_prio;

  auto dci = vk_struct<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &dqci;
  if (enable_coop_mat) {
    dci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.data();
    dci.pNext = &vk13_feat;
  }
  if (vkCreateDevice(impl_->physical, &dci, nullptr, &impl_->device) != VK_SUCCESS) {
    if (enable_coop_mat) {
      enable_coop_mat = false;
      dci.enabledExtensionCount = 0;
      dci.ppEnabledExtensionNames = nullptr;
      dci.pNext = nullptr;
      if (vkCreateDevice(impl_->physical, &dci, nullptr, &impl_->device) != VK_SUCCESS) {
        err = "Gemma4VulkanRuntime: vkCreateDevice failed";
        impl_->shutdown_locked();
        return false;
      }
    } else {
      err = "Gemma4VulkanRuntime: vkCreateDevice failed";
      impl_->shutdown_locked();
      return false;
    }
  }
  vkGetDeviceQueue(impl_->device, impl_->queue_family, 0, &impl_->queue);

  auto cpci = vk_struct<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpci.queueFamilyIndex = impl_->queue_family;
  if (vkCreateCommandPool(impl_->device, &cpci, nullptr, &impl_->cmd_pool) != VK_SUCCESS) {
    err = "Gemma4VulkanRuntime: vkCreateCommandPool failed";
    impl_->shutdown_locked();
    return false;
  }

  auto cbai = vk_struct<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
  cbai.commandPool = impl_->cmd_pool;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  if (vkAllocateCommandBuffers(impl_->device, &cbai, &impl_->cmd_buf) != VK_SUCCESS) {
    err = "Gemma4VulkanRuntime: vkAllocateCommandBuffers failed";
    impl_->shutdown_locked();
    return false;
  }

  auto fci = vk_struct<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
  if (vkCreateFence(impl_->device, &fci, nullptr, &impl_->fence) != VK_SUCCESS) {
    err = "Gemma4VulkanRuntime: vkCreateFence failed";
    impl_->shutdown_locked();
    return false;
  }

  VkDescriptorPoolSize pool_size{};
  pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  pool_size.descriptorCount = kMaxDescriptorSetsPerBatch * 7u;
  auto dpci = vk_struct<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
  dpci.maxSets = kMaxDescriptorSetsPerBatch;
  dpci.poolSizeCount = 1;
  dpci.pPoolSizes = &pool_size;
  if (vkCreateDescriptorPool(impl_->device, &dpci, nullptr, &impl_->desc_pool) != VK_SUCCESS) {
    err = "Gemma4VulkanRuntime: vkCreateDescriptorPool failed";
    impl_->shutdown_locked();
    return false;
  }

  if (!impl_->alloc_buffer_locked(256u, true, impl_->dummy_zero, err)) {
    impl_->shutdown_locked();
    return false;
  }
  std::memset(impl_->dummy_zero.mapped, 0, impl_->dummy_zero.size);

  if (!create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_gemv_q8, sizeof(kGemma4Spv_gemma4_gemv_q8), 4, 20,
                               impl_->gemv_q8, err) ||
      !create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_gemm_bf16, sizeof(kGemma4Spv_gemma4_gemm_bf16), 4, 24,
                               impl_->gemm_bf16, err) ||
      !create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_gemm_bf16_tiled, sizeof(kGemma4Spv_gemma4_gemm_bf16_tiled), 4, 24,
                               impl_->gemm_bf16_tiled, err) ||
      !create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_rmsnorm, sizeof(kGemma4Spv_gemma4_rmsnorm), 3, 16,
                               impl_->rmsnorm, err) ||
      !create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_rope, sizeof(kGemma4Spv_gemma4_rope), 2, 24,
                               impl_->rope, err) ||
      !create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_attn, sizeof(kGemma4Spv_gemma4_attn), 4, 32,
                               impl_->attn, err) ||
      !create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_attn_rows, sizeof(kGemma4Spv_gemma4_attn_rows), 5, 32,
                               impl_->attn_rows, err) ||
      !create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_attn_tail, sizeof(kGemma4Spv_gemma4_attn_tail), 7, 24,
                               impl_->attn_tail, err) ||
      !create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_geglu_clip, sizeof(kGemma4Spv_gemma4_geglu_clip), 3,
                               16, impl_->elementwise, err) ||
      !create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_vision_attn, sizeof(kGemma4Spv_gemma4_vision_attn), 5,
                               16, impl_->vision_attn, err) ||
      !create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_kv_write, sizeof(kGemma4Spv_gemma4_kv_write), 4,
                               20, impl_->kv_write, err) ||
      !create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_layout_ops, sizeof(kGemma4Spv_gemma4_layout_ops), 3,
                               24, impl_->layout_ops, err) ||
      !create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_engram_gate, sizeof(kGemma4Spv_gemma4_engram_gate), 5,
                               16, impl_->engram_gate, err) ||
      !create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_engram_v3_gate_sconv,
                               sizeof(kGemma4Spv_gemma4_engram_v3_gate_sconv), 7, 28,
                               impl_->engram_v3_gate, err)) {
    impl_->shutdown_locked();
    return false;
  }

  if (enable_coop_mat) {
    std::string cm_err;
    if (create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_gemm_bf16_wmma,
                                sizeof(kGemma4Spv_gemma4_gemm_bf16_wmma), 4, 24,
                                impl_->gemm_bf16_wmma, cm_err, wmma_req_sg_size) &&
        create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_gemm_f16_wmma_m32,
                                sizeof(kGemma4Spv_gemma4_gemm_f16_wmma_m32), 4, 24,
                                impl_->gemm_f16_wmma_m32, cm_err, wmma_req_sg_size) &&
        create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_gemm_f16_wmma_n32,
                                sizeof(kGemma4Spv_gemma4_gemm_f16_wmma_n32), 4, 24,
                                impl_->gemm_f16_wmma_n32, cm_err, wmma_req_sg_size) &&
        create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_gemm_f16_wmma_m32n16,
                                sizeof(kGemma4Spv_gemma4_gemm_f16_wmma_m32n16), 4, 24,
                                impl_->gemm_f16_wmma_m32n16, cm_err, wmma_req_sg_size)) {
      impl_->has_coop_mat = true;
      std::string tile_err;
      impl_->has_f16_tiles =
          create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_tile_f16,
                                  sizeof(kGemma4Spv_gemma4_tile_f16), 2, 8, impl_->tile_f16, tile_err) &&
          create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_gemm_f16_tiles,
                                  sizeof(kGemma4Spv_gemma4_gemm_f16_tiles), 3, 16,
                                  impl_->gemm_f16_tiles, tile_err, wmma_req_sg_size);
      impl_->wmma_subgroup_size = wmma_req_sg_size;
    } else {
      destroy_pipeline(impl_->device, impl_->gemm_bf16_wmma);
      destroy_pipeline(impl_->device, impl_->gemm_f16_wmma_m32);
      destroy_pipeline(impl_->device, impl_->gemm_f16_wmma_n32);
      destroy_pipeline(impl_->device, impl_->gemm_f16_wmma_m32n16);
    }
  }

  impl_->initialized = true;
  return true;
}

void Gemma4VulkanRuntime::shutdown() noexcept {
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->shutdown_locked();
}

bool Gemma4VulkanRuntime::is_initialized() const noexcept { return impl_->initialized; }
bool Gemma4VulkanRuntime::supports_fp16_wmma() const noexcept { return impl_->has_coop_mat; }
bool Gemma4VulkanRuntime::supports_f16_tiles() const noexcept { return impl_->has_f16_tiles; }
const VulkanDeviceInfo& Gemma4VulkanRuntime::device_info() const noexcept { return impl_->info; }
uint64_t Gemma4VulkanRuntime::max_vram_budget_bytes() const noexcept { return impl_->max_vram_budget; }
void Gemma4VulkanRuntime::set_max_vram_budget_bytes(uint64_t bytes) noexcept {
  impl_->max_vram_budget = bytes;
}

bool Gemma4VulkanRuntime::alloc_buffer(uint64_t bytes,
                                       bool host_visible,
                                       VulkanBuffer& out,
                                       std::string& err) {
  return impl_->alloc_buffer_locked(bytes, host_visible, out, err);
}

void Gemma4VulkanRuntime::free_buffer(VulkanBuffer& buf) noexcept {
  impl_->free_buffer_locked(buf);
}

bool Gemma4VulkanRuntime::upload(const VulkanBuffer& dst,
                                 const void* src,
                                 uint64_t bytes,
                                 uint64_t dst_offset,
                                 std::string& err) {
  if (bytes == 0) return true;
  if (!dst.valid() || !src || dst_offset + bytes > dst.size) {
    err = "Gemma4VulkanRuntime: invalid upload range";
    return false;
  }
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (dst.host_visible && dst.mapped) {
    std::memcpy(static_cast<uint8_t*>(dst.mapped) + dst_offset, src, bytes);
    return true;
  }
  if (!impl_->ensure_staging(bytes, err)) return false;
  std::memcpy(impl_->staging.mapped, src, bytes);
  return impl_->submit_copy(reinterpret_cast<VkBuffer>(impl_->staging.handle), 0,
                            reinterpret_cast<VkBuffer>(dst.handle), dst_offset, bytes, err);
}

bool Gemma4VulkanRuntime::download(void* dst,
                                   const VulkanBuffer& src,
                                   uint64_t bytes,
                                   uint64_t src_offset,
                                   std::string& err) {
  if (bytes == 0) return true;
  if (!src.valid() || !dst || src_offset + bytes > src.size) {
    err = "Gemma4VulkanRuntime: invalid download range";
    return false;
  }
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (src.host_visible && src.mapped) {
    std::memcpy(dst, static_cast<const uint8_t*>(src.mapped) + src_offset, bytes);
    return true;
  }
  if (!impl_->ensure_staging(bytes, err)) return false;
  if (!impl_->submit_copy(reinterpret_cast<VkBuffer>(src.handle), src_offset,
                          reinterpret_cast<VkBuffer>(impl_->staging.handle), 0, bytes, err)) {
    return false;
  }
  std::memcpy(dst, impl_->staging.mapped, bytes);
  return true;
}

bool Gemma4VulkanRuntime::begin_batch(std::string& err) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (!impl_->initialized) {
    err = "Gemma4VulkanRuntime: runtime not initialized";
    return false;
  }
  if (impl_->in_batch) {
    err = "Gemma4VulkanRuntime: already inside a compute batch";
    return false;
  }
  if (vkResetDescriptorPool(impl_->device, impl_->desc_pool, 0) != VK_SUCCESS ||
      vkResetCommandBuffer(impl_->cmd_buf, 0) != VK_SUCCESS) {
    err = "Gemma4VulkanRuntime: batch reset failed";
    return false;
  }
  auto bi = vk_struct<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (vkBeginCommandBuffer(impl_->cmd_buf, &bi) != VK_SUCCESS) {
    err = "Gemma4VulkanRuntime: vkBeginCommandBuffer failed";
    return false;
  }
  impl_->in_batch = true;
  impl_->auto_barrier = true;
  impl_->x_tiled = {};
  return true;
}

void Gemma4VulkanRuntime::set_auto_barrier(bool enable) noexcept {
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->auto_barrier = enable;
}

void Gemma4VulkanRuntime::emit_barrier() noexcept {
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (!impl_->in_batch) return;
  impl_->compute_barrier();
}

bool Gemma4VulkanRuntime::end_and_submit(std::string& err) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (!impl_->in_batch) {
    err = "Gemma4VulkanRuntime: end_and_submit called outside batch";
    return false;
  }
  impl_->in_batch = false;
  const bool ok = [&] {
    if (vkEndCommandBuffer(impl_->cmd_buf) != VK_SUCCESS) {
      err = "Gemma4VulkanRuntime: vkEndCommandBuffer failed";
      return false;
    }
    vkResetFences(impl_->device, 1, &impl_->fence);
    auto si = vk_struct<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    si.commandBufferCount = 1;
    si.pCommandBuffers = &impl_->cmd_buf;
    if (vkQueueSubmit(impl_->queue, 1, &si, impl_->fence) != VK_SUCCESS) {
      err = "Gemma4VulkanRuntime: vkQueueSubmit failed";
      return false;
    }
    if (vkWaitForFences(impl_->device, 1, &impl_->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
      err = "Gemma4VulkanRuntime: vkWaitForFences failed";
      return false;
    }
    return true;
  }();
  impl_->finish_batch_copies(ok);
  return ok;
}

void Gemma4VulkanRuntime::abandon_batch() noexcept {
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (!impl_->in_batch) return;
  impl_->in_batch = false;
  impl_->auto_barrier = true;
  (void)vkEndCommandBuffer(impl_->cmd_buf);
  impl_->finish_batch_copies(false);
}

bool Gemma4VulkanRuntime::reserve_batch_host(uint64_t up_bytes, uint64_t down_bytes, std::string& err) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (impl_->in_batch) {
    err = "Gemma4VulkanRuntime: reserve_batch_host called inside a batch";
    return false;
  }
  auto fit = [&](Impl::BatchHost& host, uint64_t bytes, Impl::HostUse use) {
    if (host.buf.valid() && host.buf.size >= bytes) return true;
    impl_->free_buffer_locked(host.buf);
    return impl_->alloc_buffer_locked(bytes, true, host.buf, err, use);
  };
  return fit(impl_->batch_up, up_bytes, Impl::HostUse::Upload) &&
         fit(impl_->batch_down, down_bytes, Impl::HostUse::Read);
}

bool Gemma4VulkanRuntime::batch_upload(const VulkanBuffer& dst, const HostPiece* pieces, size_t n,
                                       std::string& err) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (!impl_->in_batch || !dst.valid()) {
    err = "Gemma4VulkanRuntime: batch_upload needs an open batch and a buffer";
    return false;
  }
  uint64_t total = 0u;
  for (size_t i = 0u; i < n; ++i) {
    if (!pieces[i].src || dst.offset + pieces[i].dst_offset + pieces[i].bytes > dst.size) {
      err = "Gemma4VulkanRuntime: invalid batch upload range";
      return false;
    }
    total += pieces[i].bytes;
  }
  if (total == 0u) return true;
  uint64_t at = 0u;
  if (!impl_->batch_host_room(impl_->batch_up, total, Impl::HostUse::Upload, at, err)) return false;
  auto* host = static_cast<uint8_t*>(impl_->batch_up.buf.mapped);
  std::vector<VkBufferCopy> regions;
  for (size_t i = 0u; i < n; ++i) {
    const auto& p = pieces[i];
    if (p.bytes == 0u) continue;
    std::memcpy(host + at, p.src, p.bytes);
    const uint64_t to = dst.offset + p.dst_offset;
    if (!regions.empty() && regions.back().dstOffset + regions.back().size == to) {
      regions.back().size += p.bytes;
    } else {
      regions.push_back({at, to, p.bytes});
    }
    at += p.bytes;
  }
  impl_->record_copy(reinterpret_cast<VkBuffer>(impl_->batch_up.buf.handle),
                     reinterpret_cast<VkBuffer>(dst.handle), regions, false);
  return true;
}

bool Gemma4VulkanRuntime::batch_copy(const VulkanBuffer& src, const VulkanBuffer& dst,
                                     const CopyPiece* pieces, size_t n, std::string& err) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (!impl_->in_batch || !src.valid() || !dst.valid() || src.handle == dst.handle) {
    err = "Gemma4VulkanRuntime: batch_copy needs an open batch and two buffers";
    return false;
  }
  std::vector<VkBufferCopy> regions;
  for (size_t i = 0u; i < n; ++i) {
    const auto& p = pieces[i];
    if (src.offset + p.src_offset + p.bytes > src.size ||
        dst.offset + p.dst_offset + p.bytes > dst.size) {
      err = "Gemma4VulkanRuntime: invalid batch copy range";
      return false;
    }
    if (p.bytes > 0u) {
      regions.push_back({src.offset + p.src_offset, dst.offset + p.dst_offset, p.bytes});
    }
  }
  if (regions.empty()) return true;
  impl_->record_copy(reinterpret_cast<VkBuffer>(src.handle), reinterpret_cast<VkBuffer>(dst.handle),
                     regions, false);
  return true;
}

bool Gemma4VulkanRuntime::batch_read(const VulkanBuffer& src, const ReadPiece* pieces, size_t n,
                                     std::string& err) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (!impl_->in_batch || !src.valid()) {
    err = "Gemma4VulkanRuntime: batch_read needs an open batch and a buffer";
    return false;
  }
  uint64_t total = 0u;
  for (size_t i = 0u; i < n; ++i) {
    if (!pieces[i].dst || src.offset + pieces[i].src_offset + pieces[i].bytes > src.size) {
      err = "Gemma4VulkanRuntime: invalid batch read range";
      return false;
    }
    total += pieces[i].bytes;
  }
  if (total == 0u) return true;
  uint64_t at = 0u;
  if (!impl_->batch_host_room(impl_->batch_down, total, Impl::HostUse::Read, at, err)) return false;
  const auto* host = static_cast<const uint8_t*>(impl_->batch_down.buf.mapped);
  std::vector<VkBufferCopy> regions;
  for (size_t i = 0u; i < n; ++i) {
    const auto& p = pieces[i];
    if (p.bytes == 0u) continue;
    regions.push_back({src.offset + p.src_offset, at, p.bytes});
    impl_->batch_reads.push_back({p.dst, host + at, p.bytes});
    at += p.bytes;
  }
  impl_->record_copy(reinterpret_cast<VkBuffer>(src.handle),
                     reinterpret_cast<VkBuffer>(impl_->batch_down.buf.handle), regions, true);
  return true;
}

bool Gemma4VulkanRuntime::synchronize(std::string& err) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (!impl_->initialized) {
    err = "Gemma4VulkanRuntime: runtime not initialized";
    return false;
  }
  if (vkQueueWaitIdle(impl_->queue) != VK_SUCCESS) {
    err = "Gemma4VulkanRuntime: vkQueueWaitIdle failed";
    return false;
  }
  return true;
}

bool Gemma4VulkanRuntime::dispatch_gemv_q8(const VulkanBuffer& w_q8,
                                           const VulkanBuffer& x_f32,
                                           const VulkanBuffer* bias_f32,
                                           const VulkanBuffer& y_f32,
                                           uint32_t rows,
                                           uint32_t cols,
                                           uint32_t batch,
                                           uint32_t out_stride,
                                           std::string& err) {
  if (rows == 0 || cols == 0 || batch == 0 || (cols % 32u) != 0u) {
    err = "Gemma4VulkanRuntime: invalid Q8_0 GEMV dimensions";
    return false;
  }
  struct Push { uint32_t rows, cols, batch, has_bias, out_stride; } pc{
      rows, cols, batch, bias_f32 ? 1u : 0u, out_stride ? out_stride : rows};
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->record_and_maybe_submit(
      impl_->gemv_q8, {&w_q8, &x_f32, bias_f32, &y_f32}, &pc, sizeof(pc), rows, batch, 1u, err);
}

bool Gemma4VulkanRuntime::dispatch_gemv_fitq2(
    const VulkanBuffer& packed, const muse_fitq2::Fitq2TensorHeader& format,
    const muse_fitq2::Fitq2BlobLayout& layout, const VulkanBuffer& x_f32,
    const VulkanBuffer* bias_f32, const VulkanBuffer& y_f32, uint32_t batch,
    uint32_t out_stride, std::string& err) {
  const uint32_t rows = format.rows, cols = format.cols;
  const uint32_t stride = out_stride ? out_stride : rows;
  const uint32_t has_suh = (format.flags & muse_fitq2::kFitq2FlagHasSuhHad128) != 0;
  if (rows == 0 || (rows % 16u) != 0u || cols == 0 || (cols % 16u) != 0u ||
      (has_suh && (cols % 128u) != 0u) || batch == 0 || batch > 65535u ||
      rows / 16u > 65535u || stride < rows || format.code_id > 3u ||
      !packed.valid() || layout.total_bytes > packed.size || layout.total_bytes > UINT32_MAX ||
      layout.tiles_off != sizeof(format) || (layout.scales_off % 4u) != 0u ||
      (layout.suh_off % 4u) != 0u ||
      !x_f32.valid() || uint64_t{cols} * batch * sizeof(float) > x_f32.size ||
      !y_f32.valid() || (uint64_t{stride} * (batch - 1u) + rows) * sizeof(float) > y_f32.size ||
      (bias_f32 && (!bias_f32->valid() || uint64_t{rows} * sizeof(float) > bias_f32->size))) {
    err = "Gemma4VulkanRuntime: invalid packed FTQ2 GEMV dimensions or buffers";
    return false;
  }
  struct Push {
    uint32_t rows, cols, batch, stride, has_bias;
    uint32_t code, tile_words, scales_word, suh_word, has_suh;
    float centre;
  } pc{rows, cols, batch, stride, bias_f32 ? 1u : 0u,
       format.code_id, format.tile_words, static_cast<uint32_t>(layout.scales_off / 4u),
       static_cast<uint32_t>(layout.suh_off / 4u), has_suh, format.centre_f32};
  static_assert(sizeof(Push) == 44u);
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (!impl_->initialized) {
    err = "Gemma4VulkanRuntime: runtime not initialized";
    return false;
  }
  const uint32_t padded_batch = (batch + 31u) & ~31u;
  const uint64_t prep_bytes = uint64_t{padded_batch} * cols * sizeof(uint16_t);
  if (impl_->has_coop_mat && batch >= 16u && rows % 64u == 0u && cols % 128u == 0u &&
      padded_batch <= 65535u && prep_bytes <= (128u << 20u)) {
    if (!impl_->fitq2_prepare_f16.pipeline &&
        !create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_fitq2_prepare_f16,
                                 sizeof(kGemma4Spv_gemma4_fitq2_prepare_f16), 3, 16,
                                 impl_->fitq2_prepare_f16, err)) return false;
    if (!impl_->fitq2_wmma.pipeline &&
        !create_compute_pipeline(impl_->device, kGemma4Spv_gemma4_fitq2_wmma,
                                 sizeof(kGemma4Spv_gemma4_fitq2_wmma), 4, sizeof(Push),
                                 impl_->fitq2_wmma, err, impl_->wmma_subgroup_size)) return false;
    auto& rotated = impl_->fitq2_rotated_input;
    if (rotated.size < prep_bytes) {
      VulkanBuffer fresh;
      if (!impl_->alloc_buffer_locked(prep_bytes, false, fresh, err)) return false;
      if (rotated.valid()) {
        // Older descriptors can still refer to this activation buffer until the batch retires.
        if (impl_->in_batch) impl_->batch_retired.push_back(rotated);
        else impl_->free_buffer_locked(rotated);
      }
      rotated = fresh;
    }
    struct PrepPush { uint32_t cols, batch, suh_word, has_suh; } prep{
        cols, batch, pc.suh_word, pc.has_suh};
    // These two ops have a dependency even when two independent MLP projections
    // normally run with automatic barriers disabled.
    const bool prior_barrier = impl_->auto_barrier;
    impl_->auto_barrier = true;
    const bool ok = impl_->record_and_maybe_submit(
        impl_->fitq2_prepare_f16, {&packed, &x_f32, &rotated}, &prep, sizeof(prep),
        cols / 128u, padded_batch, 1u, err) &&
        impl_->record_and_maybe_submit(
            impl_->fitq2_wmma, {&packed, &rotated, bias_f32, &y_f32}, &pc, sizeof(pc),
            rows / 64u, padded_batch / 32u, 1u, err);
    impl_->auto_barrier = prior_barrier;
    return ok;
  }
  const bool grouped = batch >= 8u;
  auto& pipeline = grouped ? impl_->fitq2_grouped : impl_->gemv_fitq2;
  const auto* spirv = grouped ? kGemma4Spv_gemma4_fitq2_grouped : kGemma4Spv_gemma4_gemv_fitq2;
  const size_t spirv_bytes = grouped ? sizeof(kGemma4Spv_gemma4_fitq2_grouped)
                                     : sizeof(kGemma4Spv_gemma4_gemv_fitq2);
  if (!pipeline.pipeline &&
      !create_compute_pipeline(impl_->device, spirv, spirv_bytes, 4, sizeof(Push), pipeline, err)) {
    return false;
  }
  const uint32_t groups_m = grouped ? (batch + 3u) / 4u : batch;
  return impl_->record_and_maybe_submit(
      pipeline, {&packed, &x_f32, bias_f32, &y_f32}, &pc, sizeof(pc), rows / 16u, groups_m, 1u, err);
}
bool Gemma4VulkanRuntime::dispatch_gemm(const VulkanBuffer& w_buf,
                                        const VulkanBuffer& x_f32,
                                        const VulkanBuffer* bias_f32,
                                        const VulkanBuffer& y_f32,
                                        uint32_t rows,
                                        uint32_t cols,
                                        uint32_t batch,
                                        GemmDtype dtype,
                                        uint32_t out_stride,
                                        std::string& err,
                                        bool same_input) {
  if (rows == 0 || cols == 0 || batch == 0 || (dtype == GemmDtype::F16Tiles && bias_f32)) {
    err = "Gemma4VulkanRuntime: invalid GEMM dimensions";
    return false;
  }
  struct Push { uint32_t rows, cols, batch, mode, has_bias, out_stride; } pc{
      rows, cols, batch, static_cast<uint32_t>(dtype), bias_f32 ? 1u : 0u,
      out_stride ? out_stride : rows};
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (dtype == GemmDtype::F16Tiles) {
    return impl_->gemm_tiles(w_buf, x_f32, y_f32, rows, cols, batch, pc.out_stride, same_input, err);
  }
  if (dtype == GemmDtype::F16 && impl_->has_coop_mat && batch >= 8u) {
    if (rows >= 4096u && (rows % 64u) == 0u && (cols % 64u) == 0u) {
      const uint32_t gx = (rows + 63u) / 64u;
      if (batch >= 192u) {
        const uint32_t gy = (batch + 127u) / 128u;
        return impl_->record_and_maybe_submit(
            impl_->gemm_bf16_wmma, {&w_buf, &x_f32, bias_f32, &y_f32}, &pc, sizeof(pc), gx, gy, 1u,
            err);
      }
      const uint32_t gy = (batch + 31u) / 32u;
      return impl_->record_and_maybe_submit(
          impl_->gemm_f16_wmma_m32, {&w_buf, &x_f32, bias_f32, &y_f32}, &pc, sizeof(pc), gx, gy, 1u,
          err);
    }
    if (batch < 64u && (rows % 16u) == 0u && (cols % 128u) == 0u) {
      const uint32_t gx = (rows + 15u) / 16u;
      const uint32_t gy = (batch + 31u) / 32u;
      return impl_->record_and_maybe_submit(
          impl_->gemm_f16_wmma_m32n16, {&w_buf, &x_f32, bias_f32, &y_f32}, &pc, sizeof(pc), gx, gy,
          1u, err);
    }
    if ((rows % 32u) == 0u && (cols % 64u) == 0u) {
      const uint32_t gx = (rows + 31u) / 32u;
      const uint32_t gy = (batch + 63u) / 64u;
      return impl_->record_and_maybe_submit(
          impl_->gemm_f16_wmma_n32, {&w_buf, &x_f32, bias_f32, &y_f32}, &pc, sizeof(pc), gx, gy, 1u,
          err);
    }
  }
  if ((dtype == GemmDtype::BF16 || dtype == GemmDtype::F16) && batch >= 4u) {
    const uint32_t gx = (rows + 63u) / 64u;
    const uint32_t gy = (batch + 31u) / 32u;
    return impl_->record_and_maybe_submit(
        impl_->gemm_bf16_tiled, {&w_buf, &x_f32, bias_f32, &y_f32}, &pc, sizeof(pc), gx, gy, 1u,
        err);
  }
  return impl_->record_and_maybe_submit(
      impl_->gemm_bf16, {&w_buf, &x_f32, bias_f32, &y_f32}, &pc, sizeof(pc), rows, batch, 1u, err);
}

bool Gemma4VulkanRuntime::dispatch_rmsnorm(const VulkanBuffer& x_f32,
                                           const VulkanBuffer* w_buf,
                                           const VulkanBuffer& y_f32,
                                           uint32_t rows,
                                           uint32_t cols,
                                           RmsNormMode mode,
                                           float eps,
                                           std::string& err) {
  if (rows == 0 || cols == 0) {
    err = "Gemma4VulkanRuntime: invalid RMSNorm dimensions";
    return false;
  }
  struct Push { uint32_t rows, cols, mode; float eps; } pc{
      rows, cols, static_cast<uint32_t>(mode), eps};
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->record_and_maybe_submit(
      impl_->rmsnorm, {&x_f32, w_buf, &y_f32}, &pc, sizeof(pc), rows, 1u, 1u, err);
}

bool Gemma4VulkanRuntime::dispatch_rope(const VulkanBuffer& qk_f32,
                                        const VulkanBuffer& pos_i32,
                                        uint32_t num_tokens,
                                        uint32_t num_heads,
                                        uint32_t head_dim,
                                        uint32_t rotary_dim,
                                        RopeMode mode,
                                        float theta,
                                        std::string& err) {
  if (num_tokens == 0 || num_heads == 0 || head_dim == 0 || rotary_dim == 0) {
    err = "Gemma4VulkanRuntime: invalid RoPE dimensions";
    return false;
  }
  struct Push { uint32_t num_tokens, num_heads, head_dim, rotary_dim, mode; float theta; } pc{
      num_tokens, num_heads, head_dim, rotary_dim, static_cast<uint32_t>(mode), theta};
  const uint32_t pairs = (mode == RopeMode::VisionAxial2D) ? rotary_dim : (rotary_dim / 2u);
  const uint32_t gx = (pairs + 127u) / 128u;
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->record_and_maybe_submit(
      impl_->rope, {&qk_f32, &pos_i32}, &pc, sizeof(pc), gx, num_heads, num_tokens, err);
}

bool Gemma4VulkanRuntime::dispatch_attn(const VulkanBuffer& q_f32,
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
                                        std::string& err) {
  if (n_q_heads == 0 || n_kv_heads == 0 || (n_q_heads % n_kv_heads) != 0u ||
      (head_dim != 256u && head_dim != 512u) || q_rows == 0) {
    err = "Gemma4VulkanRuntime: invalid attention dimensions";
    return false;
  }
  struct Push {
    uint32_t n_q_heads, n_kv_heads, head_dim, kv_len, q_pos, sliding_win, ring_cap;
    float scale;
  } pc{n_q_heads, n_kv_heads, head_dim, kv_len, q_pos, sliding_window, ring_cap, scale};
  const uint32_t heads_per_kv = n_q_heads / n_kv_heads;
  const uint32_t gx = n_kv_heads * ((heads_per_kv + 3u) / 4u);
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->record_and_maybe_submit(
      impl_->attn, {&q_f32, &k_fp16, &v_fp16, &out_f32}, &pc, sizeof(pc), gx, q_rows, 1u,
      err);
}

bool Gemma4VulkanRuntime::dispatch_attn_rows(const VulkanBuffer& q_f32,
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
                                             std::string& err) {
  if (n_q_heads == 0 || n_kv_heads == 0 || (n_q_heads % n_kv_heads) != 0u ||
      (head_dim != 256u && head_dim != 512u) || q_rows == 0 || kv_len == 0) {
    err = "Gemma4VulkanRuntime: invalid packed attention dimensions";
    return false;
  }
  struct Push {
    uint32_t n_q_heads, n_kv_heads, head_dim, kv_len, q_pos, sliding_win, ring_cap;
    float scale;
  } pc{n_q_heads, n_kv_heads, head_dim, kv_len, 0u, 0u, 0u, scale};
  const uint32_t heads_per_kv = n_q_heads / n_kv_heads;
  const uint32_t gx = n_kv_heads * ((heads_per_kv + 3u) / 4u);
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->record_and_maybe_submit(
      impl_->attn_rows, {&q_f32, &k_fp16, &v_fp16, &out_f32, &kv_span_u32x2}, &pc, sizeof(pc), gx,
      q_rows, 1u, err);
}

bool Gemma4VulkanRuntime::dispatch_attn_shared_prefix(const VulkanBuffer& q_f32,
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
                                                      std::string& err) {
  if (n_q_heads == 0 || n_kv_heads == 0 || (n_q_heads % n_kv_heads) != 0u ||
      (head_dim != 256u && head_dim != 512u) || q_rows == 0) {
    err = "Gemma4VulkanRuntime: invalid shared-prefix attention dimensions";
    return false;
  }
  struct Push {
    uint32_t n_q_heads, n_kv_heads, head_dim, sliding_win, ring_cap;
    float scale;
  } pc{n_q_heads, n_kv_heads, head_dim, sliding_window, ring_cap, scale};
  const uint32_t heads_per_kv = n_q_heads / n_kv_heads;
  const uint32_t gx = n_kv_heads * ((heads_per_kv + 3u) / 4u);
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->record_and_maybe_submit(
      impl_->attn_tail,
      {&q_f32, &prefix_k_fp16, &prefix_v_fp16, &tail_k_fp16, &tail_v_fp16, &meta_uvec4, &out_f32},
      &pc, sizeof(pc), gx, q_rows, 1u, err);
}

bool Gemma4VulkanRuntime::dispatch_layout_ops(const VulkanBuffer& src_f32,
                                              const VulkanBuffer* idx_u32,
                                              const VulkanBuffer& dst_f32,
                                              uint32_t mode,
                                              uint32_t d0,
                                              uint32_t d1,
                                              uint32_t d2,
                                              uint32_t d3,
                                              uint32_t d4,
                                              uint32_t total_elems,
                                              std::string& err) {
  if (total_elems == 0u) return true;
  struct Push { uint32_t mode, d0, d1, d2, d3, d4; } pc{mode, d0, d1, d2, d3, d4};
  const uint32_t gx = (total_elems + 255u) / 256u;
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->record_and_maybe_submit(
      impl_->layout_ops, {&src_f32, idx_u32, &dst_f32}, &pc, sizeof(pc), gx, 1u, 1u, err);
}

bool Gemma4VulkanRuntime::dispatch_engram_gate(const VulkanBuffer& h_io_f32,
                                               const VulkanBuffer& k_raw_f32,
                                               const VulkanBuffer& v_raw_f32,
                                               const VulkanBuffer& q_norm_f32,
                                               const VulkanBuffer& k_norm_f32,
                                               uint32_t rows,
                                               uint32_t cols,
                                               float eps,
                                               float inv_sqrt_h,
                                               std::string& err) {
  if (rows == 0u || cols == 0u) return true;
  struct Push { uint32_t rows, cols; float eps, inv_sqrt_h; } pc{rows, cols, eps, inv_sqrt_h};
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->record_and_maybe_submit(
      impl_->engram_gate, {&h_io_f32, &k_raw_f32, &v_raw_f32, &q_norm_f32, &k_norm_f32},
      &pc, sizeof(pc), rows, 1u, 1u, err);
}

bool Gemma4VulkanRuntime::dispatch_engram_v3_gate(const VulkanBuffer& h_io_f32,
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
                                                  std::string& err) {
  if (rows == 0u || cols == 0u) return true;
  struct Push {
    uint32_t rows, cols, lead, k_lead, loop_step;
    float eps, inv_sqrt_h;
  } pc{rows, cols, lead, k_lead, loop_step, eps, inv_sqrt_h};
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->record_and_maybe_submit(
      impl_->engram_v3_gate,
      {&h_io_f32, &k_raw_f32, &u_ctx_f32, &q_norm_f32, &k_norm_f32, &sconv_dw_f32, &loop_gamma_f32},
      &pc, sizeof(pc), rows, 1u, 1u, err);
}

bool Gemma4VulkanRuntime::dispatch_elementwise(const VulkanBuffer& a_f32,
                                               const VulkanBuffer* b_f32,
                                               const VulkanBuffer& out_f32,
                                               uint32_t count,
                                               ElementwiseMode mode,
                                               float p0,
                                               float p1,
                                               std::string& err) {
  if (count == 0) return true;
  struct Push { uint32_t count, mode; float p0, p1; } pc{
      count, static_cast<uint32_t>(mode), p0, p1};
  const uint32_t gx = (count + 255u) / 256u;
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->record_and_maybe_submit(
      impl_->elementwise, {&a_f32, b_f32, &out_f32}, &pc, sizeof(pc), gx, 1u, 1u, err);
}

bool Gemma4VulkanRuntime::dispatch_kv_write_fp16(const VulkanBuffer& k_f32,
                                                 const VulkanBuffer& v_f32,
                                                 const VulkanBuffer& k_fp16,
                                                 const VulkanBuffer& v_fp16,
                                                 uint32_t num_tokens,
                                                 uint32_t n_kv_heads,
                                                 uint32_t head_dim,
                                                 uint32_t pos_start,
                                                 uint32_t ring_cap,
                                                 std::string& err) {
  if (num_tokens == 0 || n_kv_heads == 0 || head_dim == 0 || (head_dim % 2u) != 0u) {
    err = "Gemma4VulkanRuntime: invalid kv_write dimensions";
    return false;
  }
  struct Push {
    uint32_t num_tokens, n_kv_heads, head_dim, pos_start, ring_cap;
  } pc{num_tokens, n_kv_heads, head_dim, pos_start, ring_cap};
  const uint32_t half_hd = head_dim >> 1u;
  const uint32_t gx = (half_hd + 127u) / 128u;
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->record_and_maybe_submit(
      impl_->kv_write, {&k_f32, &v_f32, &k_fp16, &v_fp16}, &pc, sizeof(pc),
      gx, n_kv_heads, num_tokens, err);
}

bool Gemma4VulkanRuntime::dispatch_vision_attn(const VulkanBuffer& q_f32,
                                               const VulkanBuffer& k_f32,
                                               const VulkanBuffer& v_f32,
                                               const VulkanBuffer& valid_mask_u32,
                                               const VulkanBuffer& out_f32,
                                               uint32_t seq_len,
                                               uint32_t n_heads,
                                               uint32_t head_dim,
                                               float scale,
                                               std::string& err) {
  if (seq_len == 0 || n_heads == 0 || head_dim == 0 || head_dim > 64u) {
    err = "Gemma4VulkanRuntime: invalid vision attention dimensions";
    return false;
  }
  struct Push { uint32_t seq_len, n_heads, head_dim; float scale; } pc{
      seq_len, n_heads, head_dim, scale};
  const uint32_t q_tiles = (seq_len + 31u) / 32u;
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->record_and_maybe_submit(
      impl_->vision_attn, {&q_f32, &k_f32, &v_f32, &valid_mask_u32, &out_f32}, &pc, sizeof(pc),
      q_tiles, n_heads, 1u, err);
}

}  // namespace kps::keel::gemma4_vulkan

#else  // !ANNUL_HAS_GEMMA4_VULKAN

namespace kps::keel::gemma4_vulkan {

struct Gemma4VulkanRuntime::Impl {
  VulkanDeviceInfo info{};
  uint64_t max_vram_budget{4500000000ULL};
};

Gemma4VulkanRuntime::Gemma4VulkanRuntime() : impl_(std::make_unique<Impl>()) {}
Gemma4VulkanRuntime::~Gemma4VulkanRuntime() = default;

bool Gemma4VulkanRuntime::init(int, std::string& err) {
  err = "Gemma4VulkanRuntime: built without ANNUL_HAS_GEMMA4_VULKAN";
  return false;
}
void Gemma4VulkanRuntime::shutdown() noexcept {}
bool Gemma4VulkanRuntime::is_initialized() const noexcept { return false; }
bool Gemma4VulkanRuntime::supports_fp16_wmma() const noexcept { return false; }
bool Gemma4VulkanRuntime::supports_f16_tiles() const noexcept { return false; }
const VulkanDeviceInfo& Gemma4VulkanRuntime::device_info() const noexcept { return impl_->info; }
uint64_t Gemma4VulkanRuntime::max_vram_budget_bytes() const noexcept {
  return impl_->max_vram_budget;
}
void Gemma4VulkanRuntime::set_max_vram_budget_bytes(uint64_t bytes) noexcept {
  impl_->max_vram_budget = bytes;
}
bool Gemma4VulkanRuntime::alloc_buffer(uint64_t, bool, VulkanBuffer&, std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
void Gemma4VulkanRuntime::free_buffer(VulkanBuffer&) noexcept {}
bool Gemma4VulkanRuntime::upload(const VulkanBuffer&, const void*, uint64_t, uint64_t,
                                 std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::download(void*, const VulkanBuffer&, uint64_t, uint64_t,
                                   std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::begin_batch(std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::end_and_submit(std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
void Gemma4VulkanRuntime::abandon_batch() noexcept {}
bool Gemma4VulkanRuntime::reserve_batch_host(uint64_t, uint64_t, std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
void Gemma4VulkanRuntime::set_auto_barrier(bool) noexcept {}
void Gemma4VulkanRuntime::emit_barrier() noexcept {}
bool Gemma4VulkanRuntime::synchronize(std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::dispatch_gemv_q8(const VulkanBuffer&, const VulkanBuffer&,
                                           const VulkanBuffer*, const VulkanBuffer&, uint32_t,
                                           uint32_t, uint32_t, uint32_t, std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::dispatch_gemv_fitq2(const VulkanBuffer&,
    const muse_fitq2::Fitq2TensorHeader&, const muse_fitq2::Fitq2BlobLayout&,
    const VulkanBuffer&, const VulkanBuffer*, const VulkanBuffer&, uint32_t,
    uint32_t, std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::dispatch_gemm(const VulkanBuffer&, const VulkanBuffer&,
                                        const VulkanBuffer*, const VulkanBuffer&, uint32_t,
                                        uint32_t, uint32_t, GemmDtype, uint32_t, std::string& err,
                                        bool) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::dispatch_rmsnorm(const VulkanBuffer&, const VulkanBuffer*,
                                           const VulkanBuffer&, uint32_t, uint32_t, RmsNormMode,
                                           float, std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::dispatch_rope(const VulkanBuffer&, const VulkanBuffer&, uint32_t,
                                        uint32_t, uint32_t, uint32_t, RopeMode, float,
                                        std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::dispatch_attn(const VulkanBuffer&, const VulkanBuffer&,
                                        const VulkanBuffer&, const VulkanBuffer&, uint32_t,
                                        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                        uint32_t, float, std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::batch_upload(const VulkanBuffer&, const HostPiece*, size_t,
                                       std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::batch_copy(const VulkanBuffer&, const VulkanBuffer&, const CopyPiece*,
                                     size_t, std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::batch_read(const VulkanBuffer&, const ReadPiece*, size_t,
                                     std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::dispatch_attn_rows(const VulkanBuffer&, const VulkanBuffer&,
                                             const VulkanBuffer&, const VulkanBuffer&,
                                             const VulkanBuffer&, uint32_t, uint32_t, uint32_t,
                                             uint32_t, uint32_t, float, std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::dispatch_attn_shared_prefix(
    const VulkanBuffer&, const VulkanBuffer&, const VulkanBuffer&, const VulkanBuffer&,
    const VulkanBuffer&, const VulkanBuffer&, const VulkanBuffer&, uint32_t, uint32_t, uint32_t,
    uint32_t, uint32_t, uint32_t, float, std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::dispatch_layout_ops(const VulkanBuffer&, const VulkanBuffer*,
                                              const VulkanBuffer&, uint32_t, uint32_t, uint32_t,
                                              uint32_t, uint32_t, uint32_t, uint32_t,
                                              std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::dispatch_engram_gate(const VulkanBuffer&, const VulkanBuffer&,
                                               const VulkanBuffer&, const VulkanBuffer&,
                                               const VulkanBuffer&, uint32_t, uint32_t, float,
                                               float, std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::dispatch_engram_v3_gate(const VulkanBuffer&, const VulkanBuffer&,
                                                  const VulkanBuffer&, const VulkanBuffer&,
                                                  const VulkanBuffer&, const VulkanBuffer&,
                                                  const VulkanBuffer&, uint32_t, uint32_t,
                                                  uint32_t, uint32_t, uint32_t, float, float,
                                                  std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::dispatch_elementwise(const VulkanBuffer&, const VulkanBuffer*,
                                               const VulkanBuffer&, uint32_t, ElementwiseMode,
                                               float, float, std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::dispatch_kv_write_fp16(const VulkanBuffer&, const VulkanBuffer&,
                                                 const VulkanBuffer&, const VulkanBuffer&,
                                                 uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                                 std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}
bool Gemma4VulkanRuntime::dispatch_vision_attn(const VulkanBuffer&, const VulkanBuffer&,
                                               const VulkanBuffer&, const VulkanBuffer&,
                                               const VulkanBuffer&, uint32_t, uint32_t, uint32_t,
                                               float, std::string& err) {
  err = "Gemma4VulkanRuntime: Vulkan unavailable";
  return false;
}

}  // namespace kps::keel::gemma4_vulkan

#endif  // ANNUL_HAS_GEMMA4_VULKAN
