# CMake cross-compilation toolchain for x86_64-unknown-silica using Phase 1's
# first-class Silica LLVM/Clang toolchain and Platform/Silica.cmake.
get_filename_component(_MEDIA_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
get_filename_component(_WS_ROOT "${_MEDIA_ROOT}/.." ABSOLUTE)

list(PREPEND CMAKE_MODULE_PATH "${_WS_ROOT}/llvm-project/silica/cmake")

set(CMAKE_SYSTEM_NAME Silica)
set(CMAKE_SYSTEM_PROCESSOR x86_64)

set(CMAKE_C_COMPILER "${_WS_ROOT}/target/llvm-silica/bin/clang")
set(CMAKE_CXX_COMPILER "${_WS_ROOT}/target/llvm-silica/bin/clang++")
set(CMAKE_AR "${_WS_ROOT}/target/llvm-silica/bin/llvm-ar" CACHE FILEPATH "" FORCE)
set(CMAKE_RANLIB "${_WS_ROOT}/target/llvm-silica/bin/llvm-ranlib" CACHE FILEPATH "" FORCE)

set(CMAKE_C_COMPILER_TARGET x86_64-unknown-silica)
set(CMAKE_CXX_COMPILER_TARGET x86_64-unknown-silica)
set(CMAKE_SYSROOT "${_WS_ROOT}/target/sysroot-x86_64-unknown-silica")
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

set(CMAKE_C_FLAGS_INIT "--target=x86_64-unknown-silica --sysroot=${CMAKE_SYSROOT} -march=x86-64-v3 -fPIC")
set(CMAKE_CXX_FLAGS_INIT "--target=x86_64-unknown-silica --sysroot=${CMAKE_SYSROOT} -march=x86-64-v3 -fPIC")
