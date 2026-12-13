# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
#
# ApertureMatMul v2 GPU kernels and self-test.
#   CUDA: cmake -S contrib/gpu-miner -B build-gpu && cmake --build build-gpu
#   HIP:  cmake -S contrib/gpu-miner -B build-gpu -DAPERTURE_GPU_HIP=ON
cmake_minimum_required(VERSION 3.22)
project(aperture_gpu LANGUAGES C CXX)

option(APERTURE_GPU_HIP "Build for AMD GPUs with HIP instead of CUDA" OFF)
get_filename_component(APERTURE_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(APERTURE_GPU_HIP)
  enable_language(HIP)
  set_source_files_properties(src/aperture_gpu.cu PROPERTIES LANGUAGE HIP)
  set_source_files_properties(src/aperture_gpu_v1.cu PROPERTIES LANGUAGE HIP)
  set_source_files_properties(src/aperture_gpu_forward.cu PROPERTIES LANGUAGE HIP)
else()
  enable_language(CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # dp4a needs sm_61+, int8 WMMA needs sm_72+.
    set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)
  endif()
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_HIP_STANDARD 17)

add_library(aperture_blake3 STATIC src/blake3_unit.c)
target_include_directories(aperture_blake3 PUBLIC ${APERTURE_SRC}/src)

# The CPU reference and kernels come from the node sources, so the GPU path is
# always checked against exactly what consensus runs.
add_library(aperture_gpu STATIC
  src/aperture_gpu.cu
  ${APERTURE_SRC}/src/crypto/matmulpow_ticket.cpp
  ${APERTURE_SRC}/src/crypto/matmulpow_ticket_kernel.cpp
)
target_include_directories(aperture_gpu PUBLIC src ${APERTURE_SRC}/src)
target_link_libraries(aperture_gpu PUBLIC aperture_blake3)

add_executable(gpu_selftest src/gpu_selftest.cpp)
target_link_libraries(gpu_selftest aperture_gpu)

# The ApertureMatMul v1 kernel: the production proof of work.
#
# The BLAKE3 and the tree hash live in src/aperture_gpu_v1_b3.h, which the
# device kernel and the host check share, so the check below tests the code
# the device runs.
add_library(aperture_gpu_v1 STATIC
  src/aperture_gpu_v1.cu
  ${APERTURE_SRC}/src/crypto/matmulpow.cpp
)
target_include_directories(aperture_gpu_v1 PUBLIC src ${APERTURE_SRC}/src)
target_link_libraries(aperture_gpu_v1 PUBLIC aperture_blake3)

# The host check: the device math against the consensus reference, no GPU
# needed.
add_executable(aperture_gpu_v1_hostcheck
  src/aperture_gpu_v1_hostcheck.cpp
  src/aperture_gpu_v1_refportable.c
  ${APERTURE_SRC}/src/crypto/matmulpow.cpp
)
target_include_directories(aperture_gpu_v1_hostcheck PRIVATE src ${APERTURE_SRC}/src)
target_link_libraries(aperture_gpu_v1_hostcheck aperture_blake3)

# The device check: the device's hash against the node's reference, and the
# throughput against it.
add_executable(aperture_gpu_v1_selftest src/aperture_gpu_v1_selftest.cpp)
target_link_libraries(aperture_gpu_v1_selftest aperture_gpu_v1)

# The v1 GPU solo miner: the proof of work on the device, the block assembly
# with the node's own transaction and merkle code.
add_executable(aperture-gpu-v1-miner
  src/aperture_gpu_v1_miner.cpp
  ${APERTURE_SRC}/src/primitives/transaction.cpp
  ${APERTURE_SRC}/src/consensus/merkle.cpp
  ${APERTURE_SRC}/src/script/script.cpp
  ${APERTURE_SRC}/src/hash.cpp
  ${APERTURE_SRC}/src/uint256.cpp
  ${APERTURE_SRC}/src/crypto/sha256.cpp
  ${APERTURE_SRC}/src/crypto/sha512.cpp
  ${APERTURE_SRC}/src/crypto/hmac_sha512.cpp
  ${APERTURE_SRC}/src/util/strencodings.cpp
  ${APERTURE_SRC}/src/univalue/lib/univalue.cpp
  ${APERTURE_SRC}/src/univalue/lib/univalue_get.cpp
  ${APERTURE_SRC}/src/univalue/lib/univalue_read.cpp
  ${APERTURE_SRC}/src/univalue/lib/univalue_write.cpp
)
target_include_directories(aperture-gpu-v1-miner PRIVATE src ${APERTURE_SRC}/src ${APERTURE_SRC}/src/univalue/include)
target_link_libraries(aperture-gpu-v1-miner aperture_gpu_v1)

if(NOT APERTURE_GPU_HIP)
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(aperture_gpu PUBLIC CUDA::cudart)
  target_link_libraries(aperture_gpu_v1 PUBLIC CUDA::cudart)
endif()

# The cross-hardware equality test for the forward pass.
#
# The CPU side is the node's own model code - the same LinearOp that
# consensus runs - and the device side is the kernel in
# src/aperture_gpu_forward.cu. The check compares them byte for byte, over
# the model's real shapes and several token sequence lengths.
add_library(aperture_gpu_forward STATIC
  src/aperture_gpu_forward.cu
  ${APERTURE_SRC}/src/model/intmodel.cpp
  ${APERTURE_SRC}/src/model/apm.cpp
  ${APERTURE_SRC}/src/crypto/matmulpow_ticket.cpp
  ${APERTURE_SRC}/src/crypto/matmulpow_ticket_kernel.cpp
  ${APERTURE_SRC}/src/univalue/lib/univalue.cpp
  ${APERTURE_SRC}/src/univalue/lib/univalue_get.cpp
  ${APERTURE_SRC}/src/univalue/lib/univalue_read.cpp
  ${APERTURE_SRC}/src/univalue/lib/univalue_write.cpp
)
target_include_directories(aperture_gpu_forward PUBLIC src ${APERTURE_SRC}/src ${APERTURE_SRC}/src/univalue/include)
target_link_libraries(aperture_gpu_forward PUBLIC aperture_blake3)

add_executable(aperture_gpu_forward_check src/aperture_gpu_forward_check.cpp)
target_link_libraries(aperture_gpu_forward_check aperture_gpu_forward)
if(NOT APERTURE_GPU_HIP)
  target_link_libraries(aperture_gpu_forward_check CUDA::cudart)
endif()

# The Gated DeltaNet recurrence on the device, checked against the node's
# reference (src/model/deltanet.cpp) - the function consensus runs.
add_library(aperture_gpu_deltanet STATIC
  src/deltanet_gpu.cu
  ${APERTURE_SRC}/src/model/deltanet.cpp
  ${APERTURE_SRC}/src/model/intmodel.cpp
  ${APERTURE_SRC}/src/model/apm.cpp
  ${APERTURE_SRC}/src/crypto/matmulpow_ticket.cpp
  ${APERTURE_SRC}/src/crypto/matmulpow_ticket_kernel.cpp
  ${APERTURE_SRC}/src/univalue/lib/univalue.cpp
  ${APERTURE_SRC}/src/univalue/lib/univalue_get.cpp
  ${APERTURE_SRC}/src/univalue/lib/univalue_read.cpp
  ${APERTURE_SRC}/src/univalue/lib/univalue_write.cpp
)
target_include_directories(aperture_gpu_deltanet PUBLIC src ${APERTURE_SRC}/src ${APERTURE_SRC}/src/univalue/include)
target_link_libraries(aperture_gpu_deltanet PUBLIC aperture_blake3)
if(NOT APERTURE_GPU_HIP)
  target_link_libraries(aperture_gpu_deltanet PUBLIC CUDA::cudart)
endif()
add_executable(deltanet_gpu_check src/deltanet_gpu_check.cpp)
target_link_libraries(deltanet_gpu_check PRIVATE aperture_gpu_deltanet)
