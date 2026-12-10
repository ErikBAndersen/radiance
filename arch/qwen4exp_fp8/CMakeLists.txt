# Built in radiance's tree, or standalone against an installed radiance
# (`cmake -S arch/qwen4exp_fp8 -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`); see cmake/RadAddPlugin.cmake.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(qwen4exp_fp8 LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
  rad_add_plugin(qwen4exp_fp8 architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/qwen4exp_fp8.cpp)
else()
  # In tree: compile libquant's GGML block definitions in, as deepseek41 and nemotronh do, so the routed
  # experts and linears can be served as a GGUF's llama.cpp blocks (rad_ggml.h, MoeQ format 13).
  rad_add_arch_ggml_plugin(qwen4exp_fp8 ${CMAKE_CURRENT_SOURCE_DIR}/qwen4exp_fp8.cpp)
endif()
