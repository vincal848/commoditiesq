cmake_minimum_required(VERSION 3.26)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})
find_package(nanobind CONFIG REQUIRED)

# NOMINSIZE: nanobind otherwise compiles the module with -Os (size), overriding -O3.
nanobind_add_module(_core STABLE_ABI NB_STATIC NOMINSIZE cpp/bindings/module.cpp cpp/src/kalman.cpp cpp/src/hamilton.cpp cpp/src/lsmc.cpp)
target_include_directories(_core PRIVATE cpp/include)
target_compile_features(_core PRIVATE cxx_std_17)
if(MSVC)
  target_compile_options(_core PRIVATE /W4)
else()
  # No fused multiply-add contraction: clang fuses a*x + y by default on ARM,
  # which changes the last bit vs NumPy and breaks bit-identical results
  # across platforms for the same seed. MSVC does not contract by default.
  target_compile_options(_core PRIVATE -Wall -Wextra -ffp-contract=off)
endif()

install(TARGETS _core LIBRARY DESTINATION commoditiesq)
