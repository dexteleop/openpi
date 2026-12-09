cmake_minimum_required(VERSION 3.19)
project(teleavatar_joint LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
get_filename_component(demo "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/horus_sdk_demo" ABSOLUTE)
set(HORUS_DEMO_DIR "${demo}" CACHE PATH "Horus horus_sdk_demo root")
set(sdk "${HORUS_DEMO_DIR}/sdk")
set(CMAKE_BUILD_RPATH "${sdk}/lib")
set(CMAKE_INSTALL_RPATH "${sdk}/lib")
set(Python3_FIND_IMPLEMENTATIONS CPython)
find_package(Python3 3.11...<3.12 REQUIRED COMPONENTS Interpreter Development.Module)
if(NOT Python3_SOABI MATCHES "^cpython-311-")
  message(FATAL_ERROR "Expected CPython 3.11 SOABI, got ${Python3_SOABI}")
endif()
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
  OUTPUT_VARIABLE _pybind11_cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE _pybind11_cmake_rc
  ERROR_QUIET
)
set(_pybind11_hints /usr/lib/cmake/pybind11)
if(_pybind11_cmake_rc EQUAL 0 AND EXISTS "${_pybind11_cmake_dir}")
  list(PREPEND _pybind11_hints "${_pybind11_cmake_dir}")
endif()
find_package(pybind11 CONFIG REQUIRED HINTS ${_pybind11_hints})
find_package(OpenSSL REQUIRED)
find_package(Threads REQUIRED)
option(ENABLE_ASAN "Instrument wrapper and test executable" OFF)
if(ENABLE_ASAN)
  add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address)
endif()
set(arm_yaml "${CMAKE_CURRENT_SOURCE_DIR}/../../../arm_config.yml")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${arm_yaml}")
execute_process(COMMAND "${Python3_EXECUTABLE}" -c [=[
import hashlib, math, sys, yaml
from pathlib import Path
raw = Path(sys.argv[1]).read_bytes()
print('constexpr char joint_config_sha256[] = "'+hashlib.sha256(raw).hexdigest()+'";')
a=yaml.safe_load(raw)['arms']
for field in ('lower','upper','vel_limit'):
    v=a[field]*2 if field=='vel_limit' else sum((a[side][field] for side in ('left_arm','right_arm')),[])
    assert len(v)==14 and all(map(math.isfinite,v))
    if field=="vel_limit": assert min(v)>0
    if field=="lower": lo=v
    if field=="upper": assert all(l<h for l,h in zip(lo,v))
    print('constexpr std::array<double,14> '+field+' = {'+', '.join(map(str,v))+'};')
]=] "${arm_yaml}" OUTPUT_FILE "${CMAKE_CURRENT_BINARY_DIR}/joint_bounds.h" COMMAND_ERROR_IS_FATAL ANY)
file(SHA256 "${sdk}/include/talite_xrstream.h" header_hash)
if(NOT header_hash STREQUAL "6d500e76003a43979f4f8c2bee9f3dadec982294ffa9d5ea4291da748ff04f90")
  message(WARNING "SDK header SHA-256 differs from baseline (${header_hash}); relying on compile-time ABI static_asserts")
endif()
add_library(joint_core STATIC src/talite_client.cpp src/signer.cpp)
target_include_directories(joint_core PUBLIC src "${CMAKE_CURRENT_BINARY_DIR}" "${sdk}/include" "${HORUS_DEMO_DIR}/src")
target_link_libraries(joint_core PUBLIC "${sdk}/lib/libtalite_xrstream.so" OpenSSL::Crypto Threads::Threads ${CMAKE_DL_LIBS})
target_compile_definitions(joint_core PUBLIC HORUS_ROOT="${HORUS_DEMO_DIR}")
pybind11_add_module(_talite_sdk NO_EXTRAS src/pybind_module.cpp)
target_link_libraries(_talite_sdk PRIVATE joint_core)
include(CTest)
if(BUILD_TESTING)
  add_executable(talite_client_test tests/talite_client_test.cpp)
  target_link_libraries(talite_client_test PRIVATE joint_core OpenSSL::SSL)
  add_test(NAME talite_client_test COMMAND talite_client_test)
endif()
