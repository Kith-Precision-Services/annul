// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Clean-Room Linux KFD UAPI & AQL Hardware ABI Definitions.
//
// Portable C++20 definitions of the Linux AMDKFD ioctl structures/constants and
// AMD AQL hardware packet, signal, and queue control structures so host builds
// and ASan+UBSan unit suites compile cleanly on both macOS and Linux.
// On Linux with <linux/kfd_ioctl.h>, compile-time static_asserts verify exact
// sizeof, offsetof, and ioctl command number parity against the kernel UAPI.

#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__linux__) && __has_include(<linux/kfd_ioctl.h>)
#include <linux/kfd_ioctl.h>
#define KPS_CATALYST_HAS_LINUX_KFD_UAPI 1
#else
#define KPS_CATALYST_HAS_LINUX_KFD_UAPI 0
#endif

namespace kps::keel::catalyst::kfd {

// Standard Linux asm-generic ioctl encoding constants.
inline constexpr uint32_t kIocNrBits = 8u;
inline constexpr uint32_t kIocTypeBits = 8u;
inline constexpr uint32_t kIocSizeBits = 14u;
inline constexpr uint32_t kIocDirBits = 2u;

inline constexpr uint32_t kIocNrShift = 0u;
inline constexpr uint32_t kIocTypeShift = kIocNrShift + kIocNrBits;
inline constexpr uint32_t kIocSizeShift = kIocTypeShift + kIocTypeBits;
inline constexpr uint32_t kIocDirShift = kIocSizeShift + kIocSizeBits;

inline constexpr uint32_t kIocNone = 0u;
inline constexpr uint32_t kIocWrite = 1u;
inline constexpr uint32_t kIocRead = 2u;
inline constexpr uint32_t kIocReadWrite = 3u;

inline constexpr uint32_t kAmdKfdIoctlBase = static_cast<uint32_t>('K');

[[nodiscard]] constexpr unsigned long make_kfd_ioc(
    uint32_t dir, uint32_t nr, size_t size) noexcept {
  return static_cast<unsigned long>(
      ((dir & 0x3u) << kIocDirShift) |
      ((static_cast<uint32_t>(size) & 0x3FFFu) << kIocSizeShift) |
      ((kAmdKfdIoctlBase & 0xFFu) << kIocTypeShift) |
      (nr & 0xFFu));
}

// ---------------------------------------------------------------------------
// Clean-Room KFD UAPI Structures
// ---------------------------------------------------------------------------

struct KfdGetVersionArgs {
  uint32_t major_version = 0;
  uint32_t minor_version = 0;
};

struct KfdCreateQueueArgs {
  uint64_t ring_base_address = 0;
  uint64_t write_pointer_address = 0;
  uint64_t read_pointer_address = 0;
  uint64_t doorbell_offset = 0;

  uint32_t ring_size = 0;
  uint32_t gpu_id = 0;
  uint32_t queue_type = 0;
  uint32_t queue_percentage = 0;
  uint32_t queue_priority = 0;
  uint32_t queue_id = 0;

  uint64_t eop_buffer_address = 0;
  uint64_t eop_buffer_size = 0;
  uint64_t ctx_save_restore_address = 0;
  uint32_t ctx_save_restore_size = 0;
  uint32_t ctl_stack_size = 0;
  uint32_t sdma_engine_id = 0;
  uint32_t metadata_ring_size = 0;
};

struct KfdDestroyQueueArgs {
  uint32_t queue_id = 0;
  uint32_t pad = 0;
};

struct KfdProcessDeviceApertures {
  uint64_t lds_base = 0;
  uint64_t lds_limit = 0;
  uint64_t scratch_base = 0;
  uint64_t scratch_limit = 0;
  uint64_t gpuvm_base = 0;
  uint64_t gpuvm_limit = 0;
  uint32_t gpu_id = 0;
  uint32_t pad = 0;
};

struct KfdGetProcessAperturesNewArgs {
  uint64_t kfd_process_device_apertures_ptr = 0;
  uint32_t num_of_nodes = 0;
  uint32_t pad = 0;
};

struct KfdAcquireVmArgs {
  uint32_t drm_fd = 0;
  uint32_t gpu_id = 0;
};

struct KfdAllocMemoryOfGpuArgs {
  uint64_t va_addr = 0;
  uint64_t size = 0;
  uint64_t handle = 0;
  uint64_t mmap_offset = 0;
  uint32_t gpu_id = 0;
  uint32_t flags = 0;
};

struct KfdFreeMemoryOfGpuArgs {
  uint64_t handle = 0;
};

struct KfdMapMemoryToGpuArgs {
  uint64_t handle = 0;
  uint64_t device_ids_array_ptr = 0;
  uint32_t n_devices = 0;
  uint32_t n_success = 0;
};

struct KfdUnmapMemoryFromGpuArgs {
  uint64_t handle = 0;
  uint64_t device_ids_array_ptr = 0;
  uint32_t n_devices = 0;
  uint32_t n_success = 0;
};

struct KfdCreateEventArgs {
  uint64_t event_page_offset = 0;
  uint32_t event_trigger_data = 0;
  uint32_t event_type = 0;
  uint32_t auto_reset = 0;
  uint32_t node_id = 0;
  uint32_t event_id = 0;
  uint32_t event_slot_index = 0;
};

struct KfdDestroyEventArgs {
  uint32_t event_id = 0;
  uint32_t pad = 0;
};

struct KfdMemoryExceptionFailure {
  uint32_t NotPresent = 0;
  uint32_t ReadOnly = 0;
  uint32_t NoExecute = 0;
  uint32_t imprecise = 0;
};

struct KfdHsaMemoryExceptionData {
  KfdMemoryExceptionFailure failure{};
  uint64_t va = 0;
  uint32_t gpu_id = 0;
  uint32_t ErrorType = 0;
};

struct KfdHsaHwExceptionData {
  uint32_t reset_type = 0;
  uint32_t reset_cause = 0;
  uint32_t memory_lost = 0;
  uint32_t gpu_id = 0;
};

struct KfdHsaSignalEventData {
  uint64_t last_event_age = 0;
};

struct KfdEventData {
  union {
    KfdHsaMemoryExceptionData memory_exception_data;
    KfdHsaHwExceptionData hw_exception_data;
    KfdHsaSignalEventData signal_event_data;
  };
  uint64_t kfd_event_data_ext = 0;
  uint32_t event_id = 0;
  uint32_t pad = 0;

  KfdEventData() noexcept : signal_event_data{} {}
};

struct KfdWaitEventsArgs {
  uint64_t events_ptr = 0;
  uint32_t num_events = 0;
  uint32_t wait_for_all = 0;
  uint32_t timeout = 0;
  uint32_t wait_result = 0;
};

struct KfdRuntimeEnableArgs {
  uint64_t r_debug = 0;
  uint32_t mode_mask = 0;
  uint32_t capabilities_mask = 0;
};

// ---------------------------------------------------------------------------
// Clean-Room KFD Ioctl Numbers & Flags
// ---------------------------------------------------------------------------

inline constexpr unsigned long kIocGetVersion =
    make_kfd_ioc(kIocRead, 0x01u, sizeof(KfdGetVersionArgs));
inline constexpr unsigned long kIocCreateQueue =
    make_kfd_ioc(kIocReadWrite, 0x02u, sizeof(KfdCreateQueueArgs));
inline constexpr unsigned long kIocDestroyQueue =
    make_kfd_ioc(kIocReadWrite, 0x03u, sizeof(KfdDestroyQueueArgs));
inline constexpr unsigned long kIocCreateEvent =
    make_kfd_ioc(kIocReadWrite, 0x08u, sizeof(KfdCreateEventArgs));
inline constexpr unsigned long kIocDestroyEvent =
    make_kfd_ioc(kIocWrite, 0x09u, sizeof(KfdDestroyEventArgs));
inline constexpr unsigned long kIocWaitEvents =
    make_kfd_ioc(kIocReadWrite, 0x0Cu, sizeof(KfdWaitEventsArgs));
inline constexpr unsigned long kIocGetProcessAperturesNew =
    make_kfd_ioc(kIocReadWrite, 0x14u, sizeof(KfdGetProcessAperturesNewArgs));
inline constexpr unsigned long kIocAcquireVm =
    make_kfd_ioc(kIocWrite, 0x15u, sizeof(KfdAcquireVmArgs));
inline constexpr unsigned long kIocAllocMemoryOfGpu =
    make_kfd_ioc(kIocReadWrite, 0x16u, sizeof(KfdAllocMemoryOfGpuArgs));
inline constexpr unsigned long kIocFreeMemoryOfGpu =
    make_kfd_ioc(kIocWrite, 0x17u, sizeof(KfdFreeMemoryOfGpuArgs));
inline constexpr unsigned long kIocMapMemoryToGpu =
    make_kfd_ioc(kIocReadWrite, 0x18u, sizeof(KfdMapMemoryToGpuArgs));
inline constexpr unsigned long kIocUnmapMemoryFromGpu =
    make_kfd_ioc(kIocReadWrite, 0x19u, sizeof(KfdUnmapMemoryFromGpuArgs));
inline constexpr unsigned long kIocRuntimeEnable =
    make_kfd_ioc(kIocReadWrite, 0x25u, sizeof(KfdRuntimeEnableArgs));

// Runtime enable mode masks.
inline constexpr uint32_t kRuntimeEnableModeEnableMask = 1u;
inline constexpr uint32_t kRuntimeEnableModeTtmpSaveMask = 2u;

// Queue constants.
inline constexpr uint32_t kQueueTypeCompute = 0x0u;
inline constexpr uint32_t kQueueTypeSdma = 0x1u;
inline constexpr uint32_t kQueueTypeComputeAql = 0x2u;
inline constexpr uint32_t kMinQueueRingSize = 1024u;
inline constexpr uint32_t kMaxQueuePercentage = 100u;
inline constexpr uint32_t kMaxQueuePriority = 15u;

// Allocation memory types and attribute flags.
inline constexpr uint32_t kAllocMemFlagVram = (1u << 0);
inline constexpr uint32_t kAllocMemFlagGtt = (1u << 1);
inline constexpr uint32_t kAllocMemFlagUserptr = (1u << 2);
inline constexpr uint32_t kAllocMemFlagDoorbell = (1u << 3);
inline constexpr uint32_t kAllocMemFlagMmioRemap = (1u << 4);
inline constexpr uint32_t kAllocMemFlagWritable = (1u << 31);
inline constexpr uint32_t kAllocMemFlagExecutable = (1u << 30);
inline constexpr uint32_t kAllocMemFlagPublic = (1u << 29);
inline constexpr uint32_t kAllocMemFlagNoSubstitute = (1u << 28);
inline constexpr uint32_t kAllocMemFlagAqlQueueMem = (1u << 27);
inline constexpr uint32_t kAllocMemFlagCoherent = (1u << 26);
inline constexpr uint32_t kAllocMemFlagUncached = (1u << 25);
inline constexpr uint32_t kAllocMemFlagExtCoherent = (1u << 24);
inline constexpr uint32_t kAllocMemFlagContiguous = (1u << 23);

// Event types and wait result codes.
inline constexpr uint32_t kEventTypeSignal = 0u;
inline constexpr uint32_t kEventTypeHwException = 3u;
inline constexpr uint32_t kEventTypeMemory = 8u;

inline constexpr uint32_t kWaitResultComplete = 0u;
inline constexpr uint32_t kWaitResultTimeout = 1u;
inline constexpr uint32_t kWaitResultFail = 2u;

inline constexpr uint32_t kSignalEventLimit = 4096u;

}  // namespace kps::keel::catalyst::kfd

// Unconditional AMDKFD_IOC_* and KFD_IOC_* preprocessor constants on non-Linux
// or headerless hosts so portable callers use identical symbol names.
#ifndef KFD_IOC_QUEUE_TYPE_COMPUTE
#define KFD_IOC_QUEUE_TYPE_COMPUTE 0x0u
#endif
#ifndef KFD_IOC_QUEUE_TYPE_SDMA
#define KFD_IOC_QUEUE_TYPE_SDMA 0x1u
#endif
#ifndef KFD_IOC_QUEUE_TYPE_COMPUTE_AQL
#define KFD_IOC_QUEUE_TYPE_COMPUTE_AQL 0x2u
#endif
#ifndef KFD_MIN_QUEUE_RING_SIZE
#define KFD_MIN_QUEUE_RING_SIZE 1024u
#endif
#ifndef KFD_MAX_QUEUE_PERCENTAGE
#define KFD_MAX_QUEUE_PERCENTAGE 100u
#endif
#ifndef KFD_MAX_QUEUE_PRIORITY
#define KFD_MAX_QUEUE_PRIORITY 15u
#endif

#ifndef KFD_IOC_ALLOC_MEM_FLAGS_VRAM
#define KFD_IOC_ALLOC_MEM_FLAGS_VRAM (1u << 0)
#endif
#ifndef KFD_IOC_ALLOC_MEM_FLAGS_GTT
#define KFD_IOC_ALLOC_MEM_FLAGS_GTT (1u << 1)
#endif
#ifndef KFD_IOC_ALLOC_MEM_FLAGS_USERPTR
#define KFD_IOC_ALLOC_MEM_FLAGS_USERPTR (1u << 2)
#endif
#ifndef KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL
#define KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL (1u << 3)
#endif
#ifndef KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP
#define KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP (1u << 4)
#endif
#ifndef KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
#define KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE (1u << 31)
#endif
#ifndef KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
#define KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE (1u << 30)
#endif
#ifndef KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC
#define KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC (1u << 29)
#endif
#ifndef KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE
#define KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE (1u << 28)
#endif
#ifndef KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM
#define KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM (1u << 27)
#endif
#ifndef KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
#define KFD_IOC_ALLOC_MEM_FLAGS_COHERENT (1u << 26)
#endif
#ifndef KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED
#define KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED (1u << 25)
#endif
#ifndef KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT
#define KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT (1u << 24)
#endif
#ifndef KFD_IOC_ALLOC_MEM_FLAGS_CONTIGUOUS
#define KFD_IOC_ALLOC_MEM_FLAGS_CONTIGUOUS (1u << 23)
#endif

#ifndef KFD_IOC_EVENT_SIGNAL
#define KFD_IOC_EVENT_SIGNAL 0u
#endif
#ifndef KFD_IOC_EVENT_HW_EXCEPTION
#define KFD_IOC_EVENT_HW_EXCEPTION 3u
#endif
#ifndef KFD_IOC_EVENT_MEMORY
#define KFD_IOC_EVENT_MEMORY 8u
#endif

#ifndef KFD_IOC_WAIT_RESULT_COMPLETE
#define KFD_IOC_WAIT_RESULT_COMPLETE 0u
#endif
#ifndef KFD_IOC_WAIT_RESULT_TIMEOUT
#define KFD_IOC_WAIT_RESULT_TIMEOUT 1u
#endif
#ifndef KFD_IOC_WAIT_RESULT_FAIL
#define KFD_IOC_WAIT_RESULT_FAIL 2u
#endif

#ifndef KFD_SIGNAL_EVENT_LIMIT
#define KFD_SIGNAL_EVENT_LIMIT 4096u
#endif

#ifndef KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK
#define KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK 1u
#endif
#ifndef KFD_RUNTIME_ENABLE_MODE_TTMP_SAVE_MASK
#define KFD_RUNTIME_ENABLE_MODE_TTMP_SAVE_MASK 2u
#endif

#ifndef AMDKFD_IOC_GET_VERSION
#define AMDKFD_IOC_GET_VERSION (kps::keel::catalyst::kfd::kIocGetVersion)
#endif
#ifndef AMDKFD_IOC_CREATE_QUEUE
#define AMDKFD_IOC_CREATE_QUEUE (kps::keel::catalyst::kfd::kIocCreateQueue)
#endif
#ifndef AMDKFD_IOC_DESTROY_QUEUE
#define AMDKFD_IOC_DESTROY_QUEUE (kps::keel::catalyst::kfd::kIocDestroyQueue)
#endif
#ifndef AMDKFD_IOC_CREATE_EVENT
#define AMDKFD_IOC_CREATE_EVENT (kps::keel::catalyst::kfd::kIocCreateEvent)
#endif
#ifndef AMDKFD_IOC_DESTROY_EVENT
#define AMDKFD_IOC_DESTROY_EVENT (kps::keel::catalyst::kfd::kIocDestroyEvent)
#endif
#ifndef AMDKFD_IOC_WAIT_EVENTS
#define AMDKFD_IOC_WAIT_EVENTS (kps::keel::catalyst::kfd::kIocWaitEvents)
#endif
#ifndef AMDKFD_IOC_GET_PROCESS_APERTURES_NEW
#define AMDKFD_IOC_GET_PROCESS_APERTURES_NEW \
  (kps::keel::catalyst::kfd::kIocGetProcessAperturesNew)
#endif
#ifndef AMDKFD_IOC_ACQUIRE_VM
#define AMDKFD_IOC_ACQUIRE_VM (kps::keel::catalyst::kfd::kIocAcquireVm)
#endif
#ifndef AMDKFD_IOC_ALLOC_MEMORY_OF_GPU
#define AMDKFD_IOC_ALLOC_MEMORY_OF_GPU \
  (kps::keel::catalyst::kfd::kIocAllocMemoryOfGpu)
#endif
#ifndef AMDKFD_IOC_FREE_MEMORY_OF_GPU
#define AMDKFD_IOC_FREE_MEMORY_OF_GPU \
  (kps::keel::catalyst::kfd::kIocFreeMemoryOfGpu)
#endif
#ifndef AMDKFD_IOC_MAP_MEMORY_TO_GPU
#define AMDKFD_IOC_MAP_MEMORY_TO_GPU \
  (kps::keel::catalyst::kfd::kIocMapMemoryToGpu)
#endif
#ifndef AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU
#define AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU \
  (kps::keel::catalyst::kfd::kIocUnmapMemoryFromGpu)
#endif
#ifndef AMDKFD_IOC_RUNTIME_ENABLE
#define AMDKFD_IOC_RUNTIME_ENABLE \
  (kps::keel::catalyst::kfd::kIocRuntimeEnable)
#endif

// ---------------------------------------------------------------------------
// Linux Kernel UAPI Parity Static Assertions
// ---------------------------------------------------------------------------
#if KPS_CATALYST_HAS_LINUX_KFD_UAPI
namespace kps::keel::catalyst::kfd::uapi_checks {

static_assert(sizeof(KfdGetVersionArgs) == sizeof(struct kfd_ioctl_get_version_args));
static_assert(offsetof(KfdGetVersionArgs, major_version) ==
              offsetof(struct kfd_ioctl_get_version_args, major_version));
static_assert(offsetof(KfdGetVersionArgs, minor_version) ==
              offsetof(struct kfd_ioctl_get_version_args, minor_version));
static_assert(kIocGetVersion == static_cast<unsigned long>(AMDKFD_IOC_GET_VERSION));

static_assert(offsetof(KfdCreateQueueArgs, ring_base_address) ==
              offsetof(struct kfd_ioctl_create_queue_args, ring_base_address));
static_assert(offsetof(KfdCreateQueueArgs, write_pointer_address) ==
              offsetof(struct kfd_ioctl_create_queue_args, write_pointer_address));
static_assert(offsetof(KfdCreateQueueArgs, read_pointer_address) ==
              offsetof(struct kfd_ioctl_create_queue_args, read_pointer_address));
static_assert(offsetof(KfdCreateQueueArgs, doorbell_offset) ==
              offsetof(struct kfd_ioctl_create_queue_args, doorbell_offset));
static_assert(offsetof(KfdCreateQueueArgs, ring_size) ==
              offsetof(struct kfd_ioctl_create_queue_args, ring_size));
static_assert(offsetof(KfdCreateQueueArgs, gpu_id) ==
              offsetof(struct kfd_ioctl_create_queue_args, gpu_id));
static_assert(offsetof(KfdCreateQueueArgs, queue_type) ==
              offsetof(struct kfd_ioctl_create_queue_args, queue_type));
static_assert(offsetof(KfdCreateQueueArgs, queue_percentage) ==
              offsetof(struct kfd_ioctl_create_queue_args, queue_percentage));
static_assert(offsetof(KfdCreateQueueArgs, queue_priority) ==
              offsetof(struct kfd_ioctl_create_queue_args, queue_priority));
static_assert(offsetof(KfdCreateQueueArgs, queue_id) ==
              offsetof(struct kfd_ioctl_create_queue_args, queue_id));
static_assert(offsetof(KfdCreateQueueArgs, eop_buffer_address) ==
              offsetof(struct kfd_ioctl_create_queue_args, eop_buffer_address));
static_assert(offsetof(KfdCreateQueueArgs, eop_buffer_size) ==
              offsetof(struct kfd_ioctl_create_queue_args, eop_buffer_size));
static_assert(offsetof(KfdCreateQueueArgs, ctx_save_restore_address) ==
              offsetof(struct kfd_ioctl_create_queue_args, ctx_save_restore_address));
static_assert(offsetof(KfdCreateQueueArgs, ctx_save_restore_size) ==
              offsetof(struct kfd_ioctl_create_queue_args, ctx_save_restore_size));
static_assert(offsetof(KfdCreateQueueArgs, ctl_stack_size) ==
              offsetof(struct kfd_ioctl_create_queue_args, ctl_stack_size));
#if defined(KFD_IOCTL_MINOR_VERSION) && (KFD_IOCTL_MINOR_VERSION >= 22)
static_assert(sizeof(KfdCreateQueueArgs) == sizeof(struct kfd_ioctl_create_queue_args));
static_assert(offsetof(KfdCreateQueueArgs, sdma_engine_id) ==
              offsetof(struct kfd_ioctl_create_queue_args, sdma_engine_id));
static_assert(offsetof(KfdCreateQueueArgs, metadata_ring_size) ==
              offsetof(struct kfd_ioctl_create_queue_args, metadata_ring_size));
static_assert(kIocCreateQueue == static_cast<unsigned long>(AMDKFD_IOC_CREATE_QUEUE));
#endif

static_assert(sizeof(KfdDestroyQueueArgs) == sizeof(struct kfd_ioctl_destroy_queue_args));
static_assert(offsetof(KfdDestroyQueueArgs, queue_id) ==
              offsetof(struct kfd_ioctl_destroy_queue_args, queue_id));
static_assert(kIocDestroyQueue == static_cast<unsigned long>(AMDKFD_IOC_DESTROY_QUEUE));

static_assert(sizeof(KfdProcessDeviceApertures) ==
              sizeof(struct kfd_process_device_apertures));
static_assert(offsetof(KfdProcessDeviceApertures, lds_base) ==
              offsetof(struct kfd_process_device_apertures, lds_base));
static_assert(offsetof(KfdProcessDeviceApertures, scratch_base) ==
              offsetof(struct kfd_process_device_apertures, scratch_base));
static_assert(offsetof(KfdProcessDeviceApertures, gpuvm_base) ==
              offsetof(struct kfd_process_device_apertures, gpuvm_base));
static_assert(offsetof(KfdProcessDeviceApertures, gpuvm_limit) ==
              offsetof(struct kfd_process_device_apertures, gpuvm_limit));
static_assert(offsetof(KfdProcessDeviceApertures, gpu_id) ==
              offsetof(struct kfd_process_device_apertures, gpu_id));

static_assert(sizeof(KfdGetProcessAperturesNewArgs) ==
              sizeof(struct kfd_ioctl_get_process_apertures_new_args));
static_assert(offsetof(KfdGetProcessAperturesNewArgs, kfd_process_device_apertures_ptr) ==
              offsetof(struct kfd_ioctl_get_process_apertures_new_args,
                       kfd_process_device_apertures_ptr));
static_assert(offsetof(KfdGetProcessAperturesNewArgs, num_of_nodes) ==
              offsetof(struct kfd_ioctl_get_process_apertures_new_args, num_of_nodes));
static_assert(kIocGetProcessAperturesNew ==
              static_cast<unsigned long>(AMDKFD_IOC_GET_PROCESS_APERTURES_NEW));

static_assert(sizeof(KfdAcquireVmArgs) == sizeof(struct kfd_ioctl_acquire_vm_args));
static_assert(offsetof(KfdAcquireVmArgs, drm_fd) ==
              offsetof(struct kfd_ioctl_acquire_vm_args, drm_fd));
static_assert(offsetof(KfdAcquireVmArgs, gpu_id) ==
              offsetof(struct kfd_ioctl_acquire_vm_args, gpu_id));
static_assert(kIocAcquireVm == static_cast<unsigned long>(AMDKFD_IOC_ACQUIRE_VM));

static_assert(sizeof(KfdAllocMemoryOfGpuArgs) ==
              sizeof(struct kfd_ioctl_alloc_memory_of_gpu_args));
static_assert(offsetof(KfdAllocMemoryOfGpuArgs, va_addr) ==
              offsetof(struct kfd_ioctl_alloc_memory_of_gpu_args, va_addr));
static_assert(offsetof(KfdAllocMemoryOfGpuArgs, size) ==
              offsetof(struct kfd_ioctl_alloc_memory_of_gpu_args, size));
static_assert(offsetof(KfdAllocMemoryOfGpuArgs, handle) ==
              offsetof(struct kfd_ioctl_alloc_memory_of_gpu_args, handle));
static_assert(offsetof(KfdAllocMemoryOfGpuArgs, mmap_offset) ==
              offsetof(struct kfd_ioctl_alloc_memory_of_gpu_args, mmap_offset));
static_assert(offsetof(KfdAllocMemoryOfGpuArgs, gpu_id) ==
              offsetof(struct kfd_ioctl_alloc_memory_of_gpu_args, gpu_id));
static_assert(offsetof(KfdAllocMemoryOfGpuArgs, flags) ==
              offsetof(struct kfd_ioctl_alloc_memory_of_gpu_args, flags));
static_assert(kIocAllocMemoryOfGpu ==
              static_cast<unsigned long>(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU));

static_assert(sizeof(KfdFreeMemoryOfGpuArgs) ==
              sizeof(struct kfd_ioctl_free_memory_of_gpu_args));
static_assert(offsetof(KfdFreeMemoryOfGpuArgs, handle) ==
              offsetof(struct kfd_ioctl_free_memory_of_gpu_args, handle));
static_assert(kIocFreeMemoryOfGpu ==
              static_cast<unsigned long>(AMDKFD_IOC_FREE_MEMORY_OF_GPU));

static_assert(sizeof(KfdMapMemoryToGpuArgs) ==
              sizeof(struct kfd_ioctl_map_memory_to_gpu_args));
static_assert(offsetof(KfdMapMemoryToGpuArgs, handle) ==
              offsetof(struct kfd_ioctl_map_memory_to_gpu_args, handle));
static_assert(offsetof(KfdMapMemoryToGpuArgs, device_ids_array_ptr) ==
              offsetof(struct kfd_ioctl_map_memory_to_gpu_args, device_ids_array_ptr));
static_assert(offsetof(KfdMapMemoryToGpuArgs, n_devices) ==
              offsetof(struct kfd_ioctl_map_memory_to_gpu_args, n_devices));
static_assert(offsetof(KfdMapMemoryToGpuArgs, n_success) ==
              offsetof(struct kfd_ioctl_map_memory_to_gpu_args, n_success));
static_assert(kIocMapMemoryToGpu ==
              static_cast<unsigned long>(AMDKFD_IOC_MAP_MEMORY_TO_GPU));

static_assert(sizeof(KfdUnmapMemoryFromGpuArgs) ==
              sizeof(struct kfd_ioctl_unmap_memory_from_gpu_args));
static_assert(offsetof(KfdUnmapMemoryFromGpuArgs, handle) ==
              offsetof(struct kfd_ioctl_unmap_memory_from_gpu_args, handle));
static_assert(offsetof(KfdUnmapMemoryFromGpuArgs, device_ids_array_ptr) ==
              offsetof(struct kfd_ioctl_unmap_memory_from_gpu_args, device_ids_array_ptr));
static_assert(offsetof(KfdUnmapMemoryFromGpuArgs, n_devices) ==
              offsetof(struct kfd_ioctl_unmap_memory_from_gpu_args, n_devices));
static_assert(offsetof(KfdUnmapMemoryFromGpuArgs, n_success) ==
              offsetof(struct kfd_ioctl_unmap_memory_from_gpu_args, n_success));
static_assert(kIocUnmapMemoryFromGpu ==
              static_cast<unsigned long>(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU));

static_assert(sizeof(KfdCreateEventArgs) == sizeof(struct kfd_ioctl_create_event_args));
static_assert(offsetof(KfdCreateEventArgs, event_page_offset) ==
              offsetof(struct kfd_ioctl_create_event_args, event_page_offset));
static_assert(offsetof(KfdCreateEventArgs, event_type) ==
              offsetof(struct kfd_ioctl_create_event_args, event_type));
static_assert(offsetof(KfdCreateEventArgs, auto_reset) ==
              offsetof(struct kfd_ioctl_create_event_args, auto_reset));
static_assert(offsetof(KfdCreateEventArgs, node_id) ==
              offsetof(struct kfd_ioctl_create_event_args, node_id));
static_assert(offsetof(KfdCreateEventArgs, event_id) ==
              offsetof(struct kfd_ioctl_create_event_args, event_id));
static_assert(offsetof(KfdCreateEventArgs, event_slot_index) ==
              offsetof(struct kfd_ioctl_create_event_args, event_slot_index));
static_assert(kIocCreateEvent == static_cast<unsigned long>(AMDKFD_IOC_CREATE_EVENT));

static_assert(sizeof(KfdDestroyEventArgs) == sizeof(struct kfd_ioctl_destroy_event_args));
static_assert(kIocDestroyEvent == static_cast<unsigned long>(AMDKFD_IOC_DESTROY_EVENT));

static_assert(sizeof(KfdEventData) == sizeof(struct kfd_event_data));
static_assert(offsetof(KfdEventData, kfd_event_data_ext) ==
              offsetof(struct kfd_event_data, kfd_event_data_ext));
static_assert(offsetof(KfdEventData, event_id) ==
              offsetof(struct kfd_event_data, event_id));

static_assert(sizeof(KfdWaitEventsArgs) == sizeof(struct kfd_ioctl_wait_events_args));
static_assert(offsetof(KfdWaitEventsArgs, events_ptr) ==
              offsetof(struct kfd_ioctl_wait_events_args, events_ptr));
static_assert(offsetof(KfdWaitEventsArgs, num_events) ==
              offsetof(struct kfd_ioctl_wait_events_args, num_events));
static_assert(offsetof(KfdWaitEventsArgs, wait_for_all) ==
              offsetof(struct kfd_ioctl_wait_events_args, wait_for_all));
static_assert(offsetof(KfdWaitEventsArgs, timeout) ==
              offsetof(struct kfd_ioctl_wait_events_args, timeout));
static_assert(offsetof(KfdWaitEventsArgs, wait_result) ==
              offsetof(struct kfd_ioctl_wait_events_args, wait_result));
static_assert(kIocWaitEvents == static_cast<unsigned long>(AMDKFD_IOC_WAIT_EVENTS));

#if defined(AMDKFD_IOC_RUNTIME_ENABLE)
static_assert(sizeof(KfdRuntimeEnableArgs) ==
              sizeof(struct kfd_ioctl_runtime_enable_args));
static_assert(offsetof(KfdRuntimeEnableArgs, r_debug) ==
              offsetof(struct kfd_ioctl_runtime_enable_args, r_debug));
static_assert(offsetof(KfdRuntimeEnableArgs, mode_mask) ==
              offsetof(struct kfd_ioctl_runtime_enable_args, mode_mask));
static_assert(offsetof(KfdRuntimeEnableArgs, capabilities_mask) ==
              offsetof(struct kfd_ioctl_runtime_enable_args, capabilities_mask));
static_assert(kIocRuntimeEnable ==
              static_cast<unsigned long>(AMDKFD_IOC_RUNTIME_ENABLE));
static_assert(kRuntimeEnableModeEnableMask ==
              static_cast<uint32_t>(KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK));
static_assert(kRuntimeEnableModeTtmpSaveMask ==
              static_cast<uint32_t>(KFD_RUNTIME_ENABLE_MODE_TTMP_SAVE_MASK));
#endif

static_assert(kAllocMemFlagVram == static_cast<uint32_t>(KFD_IOC_ALLOC_MEM_FLAGS_VRAM));
static_assert(kAllocMemFlagGtt == static_cast<uint32_t>(KFD_IOC_ALLOC_MEM_FLAGS_GTT));
static_assert(kAllocMemFlagWritable ==
              static_cast<uint32_t>(KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE));
static_assert(kAllocMemFlagExecutable ==
              static_cast<uint32_t>(KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE));
static_assert(kAllocMemFlagPublic ==
              static_cast<uint32_t>(KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC));
static_assert(kAllocMemFlagNoSubstitute ==
              static_cast<uint32_t>(KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE));
static_assert(kAllocMemFlagAqlQueueMem ==
              static_cast<uint32_t>(KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM));
static_assert(kAllocMemFlagCoherent ==
              static_cast<uint32_t>(KFD_IOC_ALLOC_MEM_FLAGS_COHERENT));
static_assert(kAllocMemFlagUncached ==
              static_cast<uint32_t>(KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED));
static_assert(kAllocMemFlagExtCoherent ==
              static_cast<uint32_t>(KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT));
static_assert(kQueueTypeComputeAql ==
              static_cast<uint32_t>(KFD_IOC_QUEUE_TYPE_COMPUTE_AQL));
static_assert(kEventTypeSignal == static_cast<uint32_t>(KFD_IOC_EVENT_SIGNAL));
static_assert(kWaitResultComplete ==
              static_cast<uint32_t>(KFD_IOC_WAIT_RESULT_COMPLETE));
static_assert(kWaitResultTimeout ==
              static_cast<uint32_t>(KFD_IOC_WAIT_RESULT_TIMEOUT));
static_assert(kWaitResultFail == static_cast<uint32_t>(KFD_IOC_WAIT_RESULT_FAIL));

}  // namespace kps::keel::catalyst::kfd::uapi_checks
#endif

// ---------------------------------------------------------------------------
// Clean-Room AMD AQL Hardware ABI Structures
// ---------------------------------------------------------------------------
namespace kps::keel::catalyst {

inline constexpr uint8_t kAqlPacketTypeVendorSpecific = 0u;
inline constexpr uint8_t kAqlPacketTypeInvalid = 1u;
inline constexpr uint8_t kAqlPacketTypeKernelDispatch = 2u;
inline constexpr uint8_t kAqlPacketTypeBarrierAnd = 3u;
inline constexpr uint8_t kAqlPacketTypeAgentDispatch = 4u;
inline constexpr uint8_t kAqlPacketTypeBarrierOr = 5u;

inline constexpr uint8_t kAqlFenceScopeNone = 0u;
inline constexpr uint8_t kAqlFenceScopeAgent = 1u;
inline constexpr uint8_t kAqlFenceScopeSystem = 2u;

inline constexpr int64_t kAqlSignalKindInvalid = 0;
inline constexpr int64_t kAqlSignalKindUser = 1;
inline constexpr int64_t kAqlSignalKindDoorbell = -1;

inline constexpr uint32_t kAqlQueueTypeMulti = 0u;
inline constexpr uint32_t kAqlQueueFeatureKernelDispatch = 1u;

inline constexpr uint32_t kAqlQueuePropEnableTrapHandler = (1u << 0);
inline constexpr uint32_t kAqlQueuePropIsPtr64 = (1u << 1);
inline constexpr uint32_t kAqlQueuePropEnableProfiling = (1u << 3);

[[nodiscard]] constexpr uint16_t make_aql_header(
    uint8_t type,
    bool barrier,
    uint8_t acquire_fence_scope,
    uint8_t release_fence_scope) noexcept {
  return static_cast<uint16_t>(
      static_cast<uint16_t>(type) |
      (static_cast<uint16_t>(barrier ? 1u : 0u) << 8) |
      (static_cast<uint16_t>(acquire_fence_scope & 0x3u) << 9) |
      (static_cast<uint16_t>(release_fence_scope & 0x3u) << 11));
}

[[nodiscard]] constexpr uint16_t make_aql_setup(uint16_t dimensions) noexcept {
  return static_cast<uint16_t>(dimensions & 0x3u);
}

[[nodiscard]] constexpr uint8_t aql_header_type(uint16_t header) noexcept {
  return static_cast<uint8_t>(header & 0xFFu);
}

[[nodiscard]] constexpr bool aql_header_barrier(uint16_t header) noexcept {
  return ((header >> 8) & 0x1u) != 0u;
}

[[nodiscard]] constexpr uint8_t aql_header_acquire_scope(uint16_t header) noexcept {
  return static_cast<uint8_t>((header >> 9) & 0x3u);
}

[[nodiscard]] constexpr uint8_t aql_header_release_scope(uint16_t header) noexcept {
  return static_cast<uint8_t>((header >> 11) & 0x3u);
}

// 64-byte AQL Kernel Dispatch Packet (Hardware ABI).
struct AqlKernelDispatchPacket {
  uint16_t header = make_aql_header(kAqlPacketTypeInvalid, false, 0, 0);
  uint16_t setup = 0;
  uint16_t workgroup_size_x = 1;
  uint16_t workgroup_size_y = 1;
  uint16_t workgroup_size_z = 1;
  uint16_t reserved0 = 0;
  uint32_t grid_size_x = 1;
  uint32_t grid_size_y = 1;
  uint32_t grid_size_z = 1;
  uint32_t private_segment_size = 0;
  uint32_t group_segment_size = 0;
  uint64_t kernel_object = 0;
  uint64_t kernarg_address = 0;
  uint64_t reserved2 = 0;
  uint64_t completion_signal = 0;
};
static_assert(sizeof(AqlKernelDispatchPacket) == 64);
static_assert(offsetof(AqlKernelDispatchPacket, header) == 0);
static_assert(offsetof(AqlKernelDispatchPacket, setup) == 2);
static_assert(offsetof(AqlKernelDispatchPacket, workgroup_size_x) == 4);
static_assert(offsetof(AqlKernelDispatchPacket, grid_size_x) == 12);
static_assert(offsetof(AqlKernelDispatchPacket, private_segment_size) == 24);
static_assert(offsetof(AqlKernelDispatchPacket, group_segment_size) == 28);
static_assert(offsetof(AqlKernelDispatchPacket, kernel_object) == 32);
static_assert(offsetof(AqlKernelDispatchPacket, kernarg_address) == 40);
static_assert(offsetof(AqlKernelDispatchPacket, completion_signal) == 56);

// 64-byte AQL Barrier-AND Packet (Hardware ABI).
struct AqlBarrierAndPacket {
  uint16_t header = make_aql_header(kAqlPacketTypeBarrierAnd, true,
                                    kAqlFenceScopeSystem, kAqlFenceScopeSystem);
  uint16_t reserved0 = 0;
  uint32_t reserved1 = 0;
  uint64_t dep_signal[5] = {};
  uint64_t reserved2 = 0;
  uint64_t completion_signal = 0;
};
static_assert(sizeof(AqlBarrierAndPacket) == 64);
static_assert(offsetof(AqlBarrierAndPacket, dep_signal) == 8);
static_assert(offsetof(AqlBarrierAndPacket, completion_signal) == 56);

// 64-byte aligned AMD Signal Block (Hardware ABI).
struct alignas(64) AqlSignal {
  int64_t kind = kAqlSignalKindUser;
  union {
    int64_t value;
    uint64_t legacy_hardware_mailbox_ptr;
  };
  uint64_t event_mailbox_ptr = 0;
  uint32_t event_id = 0;
  uint32_t reserved1 = 0;
  uint64_t start_ts = 0;
  uint64_t end_ts = 0;
  uint64_t queue_ptr = 0;
  uint32_t reserved2[2] = {0, 0};

  AqlSignal() noexcept : value(0) {}
};
static_assert(sizeof(AqlSignal) == 64);
static_assert(alignof(AqlSignal) == 64);
static_assert(offsetof(AqlSignal, kind) == 0);
static_assert(offsetof(AqlSignal, value) == 8);
static_assert(offsetof(AqlSignal, event_mailbox_ptr) == 16);
static_assert(offsetof(AqlSignal, event_id) == 24);
static_assert(offsetof(AqlSignal, start_ts) == 32);
static_assert(offsetof(AqlSignal, end_ts) == 40);

// 4096-byte page-aligned AMD Queue Control Block (Hardware ABI).
struct alignas(4096) AqlQueueControl {
  // Standard 40-byte queue header.
  uint32_t type = kAqlQueueTypeMulti;
  uint32_t features = kAqlQueueFeatureKernelDispatch;
  uint64_t base_address = 0;
  uint64_t doorbell_signal_handle = 0;
  uint32_t size = 0;
  uint32_t reserved0 = 0;
  uint64_t id = 0;

  // Extended queue descriptor metadata.
  uint32_t reserved1[2] = {0, 0};
  uint32_t max_cu_id = 0;
  uint32_t max_wave_id = 0;
  uint64_t max_legacy_doorbell_dispatch_id_plus_1 = 0;

  // Separate cacheline for host-written dispatch index.
  alignas(64) uint64_t write_dispatch_id = 0;

  // Separate cacheline for device-written dispatch index & aperture metadata.
  alignas(64) uint64_t read_dispatch_id = 0;
  uint32_t read_dispatch_id_field_base_byte_offset = 0;
  uint32_t compute_tmpring_size = 0;
  uint32_t scratch_resource_descriptor[4] = {0, 0, 0, 0};
  uint64_t scratch_backing_memory_location = 0;
  uint64_t scratch_backing_memory_byte_size = 0;
  uint32_t scratch_wave64_lane_byte_size = 0;
  uint32_t group_segment_aperture_base_hi = 0;
  uint32_t private_segment_aperture_base_hi = 0;
  uint32_t queue_properties = kAqlQueuePropIsPtr64;

  // Dedicated signal block used as doorbell_signal target.
  alignas(64) AqlSignal doorbell_signal{};
};
static_assert(alignof(AqlQueueControl) == 4096);
static_assert(sizeof(AqlQueueControl) == 4096);
static_assert(offsetof(AqlQueueControl, write_dispatch_id) == 64);
static_assert(offsetof(AqlQueueControl, read_dispatch_id) == 128);

}  // namespace kps::keel::catalyst
