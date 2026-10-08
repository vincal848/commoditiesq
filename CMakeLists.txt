cmake_minimum_required(VERSION 3.26)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_core STABLE_ABI NB_STATIC cpp/bindings/module.cpp)
target_compile_features(_core PRIVATE cxx_std_17)
if(MSVC)
  target_compile_options(_core PRIVATE /W4)
else()
  target_compile_options(_core PRIVATE -Wall -Wextra)
endif()

install(TARGETS _core LIBRARY DESTINATION commoditiesq)
