cmake_minimum_required(VERSION 3.18)
project(periodic_zeta_cuda CXX)

option(ZETA_BUILD_GPU "Build the CUDA executable" ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(ZETA_BUILD_GPU)
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)  # RTX 30 series; override for other GPUs
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 14)
  add_executable(zeta3pcf src/main.cpp src/count_gpu.cu)
  target_include_directories(zeta3pcf PRIVATE src)

  add_executable(xi2pcf src/xi_main.cpp src/pairs_gpu.cu)
  target_include_directories(xi2pcf PRIVATE src)

  # `cmake --install build` installs the programs as `pzc` (3PCF) and `pzc2` (2PCF), plus the
  # example parameter files under share/pzc.
  include(GNUInstallDirs)
  install(PROGRAMS $<TARGET_FILE:zeta3pcf> DESTINATION ${CMAKE_INSTALL_BINDIR} RENAME pzc)
  install(PROGRAMS $<TARGET_FILE:xi2pcf> DESTINATION ${CMAKE_INSTALL_BINDIR} RENAME pzc2)
  install(FILES parameter.ini parameter_2pcf.ini DESTINATION ${CMAKE_INSTALL_DATADIR}/pzc)
endif()

# CPU build of the same counting code, only for the tests.
add_executable(zeta3pcf_cpu_test src/main.cpp tests/count_cpu.cpp)
target_include_directories(zeta3pcf_cpu_test PRIVATE src)
add_executable(xi2pcf_cpu_test src/xi_main.cpp tests/pairs_cpu.cpp)
target_include_directories(xi2pcf_cpu_test PRIVATE src)

enable_testing()
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  add_test(NAME counts_cpu
           COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_counts.py
                   $<TARGET_FILE:zeta3pcf_cpu_test>)
  add_test(NAME pairs_cpu
           COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_pairs.py
                   $<TARGET_FILE:xi2pcf_cpu_test>)
  if(ZETA_BUILD_GPU)
    add_test(NAME counts_gpu
             COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_counts.py
                     $<TARGET_FILE:zeta3pcf>)
    add_test(NAME pairs_gpu
             COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_pairs.py
                     $<TARGET_FILE:xi2pcf>)
  endif()
endif()
