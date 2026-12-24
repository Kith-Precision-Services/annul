# ROCm-free offline HIP shim

This directory is an optional, clean-room device-header shim for building Annul
HSACO files with clang without a ROCm installation. It is not used by normal
ROCm/HIP builds.

Build the Muse device module for an AMD RDNA4 (`gfx1201`) host with:

```sh
clang++-20 -x hip --cuda-device-only --offload-arch=gfx1201 \
  --no-gpu-bundle-output -nogpulib -nogpuinc \
  -DANNUL_ROCM_FREE_HIP_SHIM=1 -O3 -std=c++20 \
  -Ikeel/hip-shim/include -Ikeel/include \
  keel/src/catalyst_muse_kernels.hip -o muse_gfx1201.hsaco
```

The shim supplies only the device types, intrinsics, and math entry points needed
by the offline Muse translation unit. It does not provide a host HIP runtime and
adds no ROCm/HSA linkage. The RDNA4 WMMA fragment adaptation itself lives in
`keel/include/kps/keel/gpu_compat.hpp` and is shared with normal HIP builds.
