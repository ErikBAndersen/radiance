# Built in radiance's tree, or standalone against an installed radiance
# (`cmake -S arch/llama_fp8 -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`); see cmake/RadAddPlugin.cmake.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(llama_fp8 LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
  rad_add_plugin(llama_fp8 architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/llama_fp8.cpp)
else()
  # In tree: compile libquant's GGML block definitions in, as qwen3 does, so a llama.cpp GGUF's
  # linears can be served as its blocks (rad_ggml.h).
  rad_add_arch_ggml_plugin(llama_fp8 ${CMAKE_CURRENT_SOURCE_DIR}/llama_fp8.cpp)
endif()
