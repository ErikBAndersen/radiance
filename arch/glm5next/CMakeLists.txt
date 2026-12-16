# Built in radiance's tree, or standalone against an installed radiance
# (`cmake -S arch/glm5next -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`); see cmake/RadAddPlugin.cmake.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(glm5next LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
  rad_add_plugin(glm5next architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/glm5next.cpp)
else()
  # In tree: compile libquant's GGML block definitions in, as qwen4exp_fp8 does, so a llama.cpp
  # GGUF's linears, experts, embedding and head can be served as its blocks (rad_ggml.h).
  rad_add_arch_ggml_plugin(glm5next ${CMAKE_CURRENT_SOURCE_DIR}/glm5next.cpp)
endif()
