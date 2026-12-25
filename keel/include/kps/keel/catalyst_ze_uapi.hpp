// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Level Zero 1.x C ABI Definitions (zero third-party SDK headers).
//
// Defines the frozen binary ABI structs, handles, and enum constants required to
// load libze_loader.so.1 dynamically via dlopen() and drive Intel Xe2 / Battlemage
// discrete GPUs (Arc Pro B70 / B60, bmg-g31 / bmg-g21) with private device VRAM,
// pinned host staging USM, offline-compiled .zebin modules, and pre-baked command lists.

#pragma once

#include <cstddef>
#include <cstdint>

namespace kps::keel::catalyst_ze {

// ---------------------------------------------------------------------------
// Opaque Handles & Result Codes (Level Zero 1.x ABI)
// ---------------------------------------------------------------------------

using ze_driver_handle_t = struct _ze_driver_handle_t*;
using ze_device_handle_t = struct _ze_device_handle_t*;
using ze_context_handle_t = struct _ze_context_handle_t*;
using ze_command_queue_handle_t = struct _ze_command_queue_handle_t*;
using ze_command_list_handle_t = struct _ze_command_list_handle_t*;
using ze_fence_handle_t = struct _ze_fence_handle_t*;
using ze_event_pool_handle_t = struct _ze_event_pool_handle_t*;
using ze_event_handle_t = struct _ze_event_handle_t*;
using ze_module_handle_t = struct _ze_module_handle_t*;
using ze_module_build_log_handle_t = struct _ze_module_build_log_handle_t*;
using ze_kernel_handle_t = struct _ze_kernel_handle_t*;
using ze_physical_mem_handle_t = struct _ze_physical_mem_handle_t*;

using ze_result_t = uint32_t;
using ze_structure_type_t = uint32_t;
using ze_init_flags_t = uint32_t;
using ze_context_flags_t = uint32_t;
using ze_command_queue_flags_t = uint32_t;
using ze_command_queue_group_property_flags_t = uint32_t;
using ze_command_list_flags_t = uint32_t;
using ze_device_mem_alloc_flags_t = uint32_t;
using ze_host_mem_alloc_flags_t = uint32_t;
using ze_fence_flags_t = uint32_t;
using ze_kernel_flags_t = uint32_t;
using ze_kernel_indirect_access_flags_t = uint32_t;
using ze_physical_mem_flags_t = uint32_t;
using ze_memory_access_attribute_t = uint32_t;

inline constexpr ze_result_t ZE_RESULT_SUCCESS = 0u;
inline constexpr ze_result_t ZE_RESULT_NOT_READY = 1u;
inline constexpr ze_result_t ZE_RESULT_ERROR_DEVICE_LOST = 0x70000001u;
inline constexpr ze_result_t ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY = 0x70000002u;
inline constexpr ze_result_t ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY = 0x70000003u;
inline constexpr ze_result_t ZE_RESULT_ERROR_MODULE_BUILD_FAILURE = 0x70000004u;
inline constexpr ze_result_t ZE_RESULT_ERROR_MODULE_LINK_FAILURE = 0x70000005u;
inline constexpr ze_result_t ZE_RESULT_ERROR_DEVICE_REQUIRES_RESET = 0x70000006u;
inline constexpr ze_result_t ZE_RESULT_ERROR_DEVICE_IN_LOW_POWER_STATE = 0x70000007u;
inline constexpr ze_result_t ZE_RESULT_ERROR_INSUFFICIENT_PERMISSIONS = 0x70010000u;
inline constexpr ze_result_t ZE_RESULT_ERROR_NOT_AVAILABLE = 0x70010001u;
inline constexpr ze_result_t ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE = 0x70020000u;
inline constexpr ze_result_t ZE_RESULT_ERROR_UNINITIALIZED = 0x78000001u;
inline constexpr ze_result_t ZE_RESULT_ERROR_UNSUPPORTED_VERSION = 0x78000002u;
inline constexpr ze_result_t ZE_RESULT_ERROR_UNSUPPORTED_FEATURE = 0x78000003u;
inline constexpr ze_result_t ZE_RESULT_ERROR_INVALID_ARGUMENT = 0x78000004u;
inline constexpr ze_result_t ZE_RESULT_ERROR_INVALID_NULL_HANDLE = 0x78000005u;
inline constexpr ze_result_t ZE_RESULT_ERROR_HANDLE_OBJECT_IN_USE = 0x78000006u;
inline constexpr ze_result_t ZE_RESULT_ERROR_INVALID_NULL_POINTER = 0x78000007u;
inline constexpr ze_result_t ZE_RESULT_ERROR_INVALID_SIZE = 0x78000008u;
inline constexpr ze_result_t ZE_RESULT_ERROR_UNSUPPORTED_SIZE = 0x78000009u;
inline constexpr ze_result_t ZE_RESULT_ERROR_INVALID_ENUMERATION = 0x7800000bu;
inline constexpr ze_result_t ZE_RESULT_ERROR_INVALID_NATIVE_BINARY = 0x7800000eu;
inline constexpr ze_result_t ZE_RESULT_ERROR_INVALID_SYNCHRONIZATION_OBJECT = 0x78000011u;
inline constexpr ze_result_t ZE_RESULT_ERROR_UNKNOWN = 0x7ffffffeu;

inline constexpr ze_init_flags_t ZE_INIT_FLAG_GPU_ONLY = 1u << 0;

// Level Zero 1.x structure type tags.
inline constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES = 0x1u;
inline constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES = 0x3u;
inline constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES = 0x5u;
inline constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES = 0x8u;
inline constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC = 0x9u;
inline constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC = 0xau;
inline constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_FENCE_DESC = 0xdu;
inline constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_MODULE_DESC = 0xfu;
inline constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_KERNEL_DESC = 0x11u;
inline constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_CONTEXT_DESC = 0x16u;
inline constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC = 0x1au;
inline constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC = 0x1bu;
inline constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC = 0x20u;
inline constexpr ze_structure_type_t ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES = 0x00010006u;

inline constexpr ze_physical_mem_flags_t ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE = 1u << 0;
inline constexpr ze_memory_access_attribute_t ZE_MEMORY_ACCESS_ATTRIBUTE_NONE = 0u;
inline constexpr ze_memory_access_attribute_t ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE = 1u;

inline constexpr ze_kernel_indirect_access_flags_t ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST = 1u << 0;
inline constexpr ze_kernel_indirect_access_flags_t ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE = 1u << 1;
inline constexpr ze_kernel_indirect_access_flags_t ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED = 1u << 2;

inline constexpr uint32_t ZE_DEVICE_TYPE_GPU = 1u;

inline constexpr ze_command_queue_group_property_flags_t
    ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE = 1u << 0;
inline constexpr ze_command_queue_group_property_flags_t
    ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY = 1u << 1;
inline constexpr ze_command_queue_group_property_flags_t
    ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COOPERATIVE_KERNELS = 1u << 2;

inline constexpr uint32_t ZE_COMMAND_QUEUE_MODE_DEFAULT = 0u;
inline constexpr uint32_t ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS = 1u;
inline constexpr uint32_t ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS = 2u;

inline constexpr uint32_t ZE_COMMAND_QUEUE_PRIORITY_NORMAL = 0u;
inline constexpr uint32_t ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_HIGH = 2u;

inline constexpr ze_command_list_flags_t ZE_COMMAND_LIST_FLAG_RELAXED_ORDERING = 1u << 0;
inline constexpr ze_command_list_flags_t ZE_COMMAND_LIST_FLAG_MAXIMIZE_THROUGHPUT = 1u << 1;
inline constexpr ze_command_list_flags_t ZE_COMMAND_LIST_FLAG_EXPLICIT_ONLY = 1u << 2;
inline constexpr ze_command_list_flags_t ZE_COMMAND_LIST_FLAG_IN_ORDER = 1u << 3;

inline constexpr uint32_t ZE_MODULE_FORMAT_IL_SPIRV = 0u;
inline constexpr uint32_t ZE_MODULE_FORMAT_NATIVE = 1u;

inline constexpr uint32_t ZE_MAX_DEVICE_NAME = 256u;
inline constexpr uint32_t ZE_MAX_DEVICE_UUID_SIZE = 16u;

// ---------------------------------------------------------------------------
// ABI Structs (LP64 / x86_64 & aarch64 verified against libze_loader 1.35.0)
// ---------------------------------------------------------------------------

struct ze_device_uuid_t {
  uint8_t id[ZE_MAX_DEVICE_UUID_SIZE];
};

struct ze_device_properties_t {
  ze_structure_type_t stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
  void* pNext = nullptr;
  uint32_t type = 0;
  uint32_t vendorId = 0;
  uint32_t deviceId = 0;
  uint32_t flags = 0;
  uint32_t subdeviceId = 0;
  uint32_t coreClockRate = 0;
  uint64_t maxMemAllocSize = 0;
  uint32_t maxHardwareContexts = 0;
  uint32_t maxCommandQueuePriority = 0;
  uint32_t numThreadsPerEU = 0;
  uint32_t physicalEUSimdWidth = 0;
  uint32_t numEUsPerSubslice = 0;
  uint32_t numSubslicesPerSlice = 0;
  uint32_t numSlices = 0;
  uint64_t timerResolution = 0;
  uint32_t timestampValidBits = 0;
  uint32_t kernelTimestampValidBits = 0;
  ze_device_uuid_t uuid{};
  char name[ZE_MAX_DEVICE_NAME]{};
};

struct ze_pci_address_ext_t {
  uint32_t domain = 0;
  uint32_t bus = 0;
  uint32_t device = 0;
  uint32_t function = 0;
};

struct ze_pci_speed_ext_t {
  int32_t genVersion = 0;
  int32_t width = 0;
  int64_t maxBandwidth = 0;
};

struct ze_pci_ext_properties_t {
  ze_structure_type_t stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
  void* pNext = nullptr;
  ze_pci_address_ext_t address{};
  ze_pci_speed_ext_t maxSpeed{};
};

struct ze_device_memory_properties_t {
  ze_structure_type_t stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
  void* pNext = nullptr;
  uint32_t flags = 0;
  uint32_t maxClockRate = 0;
  uint32_t maxBusWidth = 0;
  uint64_t totalSize = 0;
  char name[ZE_MAX_DEVICE_NAME]{};
};

struct ze_command_queue_group_properties_t {
  ze_structure_type_t stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
  void* pNext = nullptr;
  ze_command_queue_group_property_flags_t flags = 0;
  size_t maxMemoryFillPatternSize = 0;
  uint32_t numQueues = 0;
};

struct ze_context_desc_t {
  ze_structure_type_t stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
  const void* pNext = nullptr;
  ze_context_flags_t flags = 0;
};

struct ze_command_queue_desc_t {
  ze_structure_type_t stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  const void* pNext = nullptr;
  uint32_t ordinal = 0;
  uint32_t index = 0;
  ze_command_queue_flags_t flags = 0;
  uint32_t mode = ZE_COMMAND_QUEUE_MODE_DEFAULT;
  uint32_t priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
};

struct ze_command_list_desc_t {
  ze_structure_type_t stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
  const void* pNext = nullptr;
  uint32_t commandQueueGroupOrdinal = 0;
  ze_command_list_flags_t flags = 0;
};

struct ze_device_mem_alloc_desc_t {
  ze_structure_type_t stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  const void* pNext = nullptr;
  ze_device_mem_alloc_flags_t flags = 0;
  uint32_t ordinal = 0;
};

struct ze_host_mem_alloc_desc_t {
  ze_structure_type_t stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
  const void* pNext = nullptr;
  ze_host_mem_alloc_flags_t flags = 0;
};

struct ze_module_desc_t {
  ze_structure_type_t stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
  const void* pNext = nullptr;
  uint32_t format = ZE_MODULE_FORMAT_NATIVE;
  size_t inputSize = 0;
  const uint8_t* pInputModule = nullptr;
  const char* pBuildFlags = nullptr;
  const void* pConstants = nullptr;
};

struct ze_kernel_desc_t {
  ze_structure_type_t stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
  const void* pNext = nullptr;
  ze_kernel_flags_t flags = 0;
  const char* pKernelName = nullptr;
};

struct ze_fence_desc_t {
  ze_structure_type_t stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
  const void* pNext = nullptr;
  ze_fence_flags_t flags = 0;
};

struct ze_group_count_t {
  uint32_t groupCountX = 1;
  uint32_t groupCountY = 1;
  uint32_t groupCountZ = 1;
};

struct ze_physical_mem_desc_t {
  ze_structure_type_t stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
  const void* pNext = nullptr;
  ze_physical_mem_flags_t flags = 0;
  size_t size = 0;
};

// Verify LP64 ABI layout invariants against Level Zero 1.x specification.
static_assert(sizeof(void*) != 8u || sizeof(ze_device_properties_t) == 368u,
              "ze_device_properties_t size mismatch");
static_assert(sizeof(void*) != 8u || offsetof(ze_device_properties_t, maxMemAllocSize) == 40u,
              "ze_device_properties_t maxMemAllocSize offset mismatch");
static_assert(sizeof(void*) != 8u || offsetof(ze_device_properties_t, name) == 112u,
              "ze_device_properties_t name offset mismatch");
static_assert(sizeof(void*) != 8u || sizeof(ze_pci_ext_properties_t) == 48u,
              "ze_pci_ext_properties_t size mismatch");
static_assert(sizeof(void*) != 8u || sizeof(ze_device_memory_properties_t) == 296u,
              "ze_device_memory_properties_t size mismatch");
static_assert(sizeof(void*) != 8u || offsetof(ze_device_memory_properties_t, totalSize) == 32u,
              "ze_device_memory_properties_t totalSize offset mismatch");
static_assert(sizeof(void*) != 8u || sizeof(ze_command_queue_group_properties_t) == 40u,
              "ze_command_queue_group_properties_t size mismatch");
static_assert(sizeof(void*) != 8u || sizeof(ze_module_desc_t) == 56u,
              "ze_module_desc_t size mismatch");
static_assert(sizeof(void*) != 8u || sizeof(ze_physical_mem_desc_t) == 32u,
              "ze_physical_mem_desc_t size mismatch");

}  // namespace kps::keel::catalyst_ze
