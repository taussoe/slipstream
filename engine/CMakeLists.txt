cmake_minimum_required(VERSION 3.24)
# DGX Spark: CUDA lives in /usr/local/cuda and nvcc is not on PATH by default
if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS /usr/local/cuda/bin/nvcc)
  set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
endif()
project(slipstream LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
# GB10 (DGX Spark): sm_121a. Kernels use mma.sync + block-scaled FP4 conversion, no tcgen05.
set(CMAKE_CUDA_ARCHITECTURES 121a)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo --expt-relaxed-constexpr")

find_package(CUDAToolkit REQUIRED)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)   # static libs are linked into libslipstream.so

add_library(vecore STATIC
  src/core/safetensors.cpp
  src/core/memory.cpp
  src/core/json.cpp
  src/core/vbin.cpp
  src/core/kv_pages.cpp
)
target_include_directories(vecore PUBLIC src)
target_link_libraries(vecore PUBLIC CUDA::cudart)

add_executable(vinspect tools/vinspect.cpp)
target_link_libraries(vinspect PRIVATE vecore)

add_executable(test_moe tests/test_moe.cu)
target_link_libraries(test_moe PRIVATE vecore)

add_executable(test_gdn tests/test_gdn.cu)
target_link_libraries(test_gdn PRIVATE vecore)

add_executable(vload tools/vload.cpp)
target_link_libraries(vload PRIVATE vecore)

# VE_SOURCE_ID: a hash of the source tree, recomputed on every build; the ranks compare it when they connect
add_custom_target(source_id ALL
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_SOURCE_DIR} -DOUT=${CMAKE_BINARY_DIR}/gen/source_id.h
          -P ${CMAKE_SOURCE_DIR}/cmake/source_id.cmake
  BYPRODUCTS ${CMAKE_BINARY_DIR}/gen/source_id.h)
add_library(vecomm STATIC src/comm/comm.cu)
add_dependencies(vecomm source_id)
target_include_directories(vecomm PUBLIC src PRIVATE ${CMAKE_BINARY_DIR}/gen)
target_link_libraries(vecomm PUBLIC CUDA::cudart ibverbs pthread)

# grammar-constrained decoding: xgrammar (tools/fetch_deps.sh), static, without its Python bindings
set(XG_DIR ${CMAKE_SOURCE_DIR}/third_party/xgrammar)
if(NOT EXISTS ${XG_DIR}/CMakeLists.txt)
  message(FATAL_ERROR "xgrammar missing: run engine/tools/fetch_deps.sh")
endif()
# xgrammar reads <build dir>/config.cmake before its own (which turns the Python bindings on)
file(WRITE ${CMAKE_BINARY_DIR}/config.cmake "set(XGRAMMAR_BUILD_PYTHON_BINDINGS OFF)\nset(XGRAMMAR_BUILD_CXX_TESTS OFF)\n")
add_subdirectory(${XG_DIR} ${CMAKE_BINARY_DIR}/xgrammar EXCLUDE_FROM_ALL)

add_library(vedflash STATIC src/models/dflash2.cu)
target_link_libraries(vedflash PUBLIC vecore vecomm)
add_library(vevision STATIC src/models/vision_tower.cu)
target_link_libraries(vevision PUBLIC vecore CUDA::cublas)
add_library(veqwen STATIC src/models/qwen4exp.cu src/models/qwen35.cu src/runtime/generator.cpp src/runtime/constraint.cpp)
target_link_libraries(veqwen PUBLIC vecore vecomm xgrammar vevision vedflash)

add_executable(test_mega tests/test_mega.cu)
target_link_libraries(test_mega PRIVATE vecore)
add_executable(test_exl3 tests/test_exl3.cu)
target_link_libraries(test_exl3 PRIVATE vecore)
add_executable(test_exl3_moe tests/test_exl3_moe.cu)
target_link_libraries(test_exl3_moe PRIVATE vecore)
add_executable(bench_x3dec tests/bench_x3dec.cu)
target_link_libraries(bench_x3dec PRIVATE vecore)
add_executable(bench_dsgemv tests/bench_dsgemv.cu)
add_executable(bench_dsdense tests/bench_dsdense.cu)
target_link_libraries(bench_dsdense PRIVATE vecore)
target_link_libraries(bench_dsgemv PRIVATE vecore)
add_executable(bench_dense tests/bench_dense.cu)
target_link_libraries(bench_dense PRIVATE vecore)
add_executable(bench_x3pf tests/bench_x3pf.cu)
target_link_libraries(bench_x3pf PRIVATE vecore)
add_executable(bench_dsx3pf tests/bench_dsx3pf.cu)
target_link_libraries(bench_dsx3pf PRIVATE vecore)
add_executable(bench_dsx3pf_nd tests/bench_dsx3pf.cu)
target_link_libraries(bench_dsx3pf_nd PRIVATE vecore)
target_compile_definitions(bench_dsx3pf_nd PRIVATE VE_X3_NODECODE)
add_executable(bench_kda tests/bench_kda.cu)
target_link_libraries(bench_kda PRIVATE vecore)
add_executable(test_x3bits tests/test_x3bits.cu)
target_link_libraries(test_x3bits PRIVATE vecore)
add_executable(test_sysmem tests/test_sysmem.cu)
target_link_libraries(test_sysmem PRIVATE vecore)

add_executable(vrun tools/vrun.cpp)
target_link_libraries(vrun PRIVATE veqwen)

add_executable(q35run tools/q35run.cpp)
target_link_libraries(q35run PRIVATE veqwen)

add_library(slipstream SHARED src/api/capi.cpp)
target_link_libraries(slipstream PRIVATE veqwen veglm vedsv41 veinkling)

add_executable(test_qsa_sparse tests/test_qsa_sparse.cu)
target_link_libraries(test_qsa_sparse PRIVATE vecore)

add_executable(vgen tools/vgen.cpp)
target_link_libraries(vgen PRIVATE veqwen)

add_executable(bench_wide tests/bench_wide.cu)
target_link_libraries(bench_wide PRIVATE vecore)


add_executable(test_comm tests/test_comm.cu)
target_link_libraries(test_comm PRIVATE vecomm)

add_executable(bench_l2 tests/bench_l2.cu)
target_link_libraries(bench_l2 PRIVATE vecore)

add_executable(test_route tests/test_route.cu)
target_link_libraries(test_route PRIVATE vecore)

add_executable(test_fp8 tests/test_fp8.cu)
target_link_libraries(test_fp8 PRIVATE vecore)

add_executable(test_moe_a4 tests/test_moe_a4.cu)
target_link_libraries(test_moe_a4 PRIVATE vecore)

add_executable(bench_moe tests/bench_moe.cu)
target_link_libraries(bench_moe PRIVATE vecore)
add_executable(bench_f16w tests/bench_f16w.cu)
target_link_libraries(bench_f16w PRIVATE vecore)
add_executable(test_nv tests/test_nv.cu)
target_link_libraries(test_nv PRIVATE vecore)
add_executable(test_dsattn tests/test_dsattn.cu)
target_link_libraries(test_dsattn PRIVATE vecore)
add_executable(test_attn_tc tests/test_attn_tc.cu)
target_link_libraries(test_attn_tc PRIVATE vecore)
add_executable(test_qsa_union tests/test_qsa_union.cu)
target_link_libraries(test_qsa_union PRIVATE vecore)

add_library(veglm STATIC src/models/glm5.cu)
target_link_libraries(veglm PUBLIC vecore vecomm vevision vedflash)
add_executable(vision_run tools/vision_run.cpp)
target_link_libraries(vision_run PRIVATE veglm)
add_executable(grun tools/grun.cpp)
target_link_libraries(grun PRIVATE veglm veqwen)
# Scheduler policy on a fake model (host only: no GPU needed to run it)
add_executable(test_scheduler tests/test_scheduler.cpp)
target_link_libraries(test_scheduler PRIVATE veqwen)
# pool-owned prefix cache: KV page bookkeeping and the generator's sequence index (host only)
add_executable(test_prefix_pool tests/test_prefix_pool.cpp)
target_link_libraries(test_prefix_pool PRIVATE veqwen)
# DeepSeek-V4.1-Flash (research/21): model + teacher-forced runner
add_library(vedsv41 STATIC src/models/dsv41.cu src/models/dsv41_dspark.cu)
target_link_libraries(vedsv41 PUBLIC vecore vecomm vevision)
add_executable(dsrun tools/dsrun.cpp)
target_link_libraries(dsrun PRIVATE vedsv41)
# Inkling-2-Mini (thinkingmachines/Inkling-2-Mini, inkling2_loop): native TP1 model + 8-token MTP + CLI runner
add_library(veinkling STATIC src/models/inkling2.cu src/models/inkling2_mtp.cu)
target_link_libraries(veinkling PUBLIC vecore vecomm)
add_executable(irun tools/irun.cpp)
target_link_libraries(irun PRIVATE veinkling veqwen)
add_executable(bench_mma_peak tests/bench_mma_peak.cu)
target_link_libraries(bench_mma_peak PRIVATE vecore)
add_executable(bench_dswide tests/bench_dswide.cu)
target_link_libraries(bench_dswide PRIVATE vecore)
add_executable(bench_dstopk tests/bench_dstopk.cu)
target_link_libraries(bench_dstopk PRIVATE vecore)
