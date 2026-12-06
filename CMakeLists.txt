cmake_minimum_required(VERSION 3.21)  # 3.21: first release with the HIP language
project(portex VERSION 0.3.0 LANGUAGES CXX)

set(PORTEX_DEVICE "NONE" CACHE STRING "Device backend: NONE, CUDA or HIP")
set_property(CACHE PORTEX_DEVICE PROPERTY STRINGS NONE CUDA HIP)
option(PORTEX_ENABLE_OPENMP "OpenMP threading for host executors" ON)
option(PORTEX_ENABLE_MPI "MPI helpers (device binding, halo exchange)" OFF)
option(PORTEX_ENABLE_MOAB "MOAB adapter (experimental, see adapter.hpp)" OFF)
option(PORTEX_BOUNDS_CHECK "Bounds checks in View::operator[]" OFF)
option(PORTEX_BUILD_TESTS "Build tests" ${PROJECT_IS_TOP_LEVEL})
option(PORTEX_BUILD_EXAMPLES "Build examples" ${PROJECT_IS_TOP_LEVEL})
option(PORTEX_WARNINGS_AS_ERRORS "Treat warnings in tests/examples as errors" OFF)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(PortexHelpers)

add_library(portex INTERFACE)
add_library(portex::portex ALIAS portex)
target_include_directories(portex INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(portex INTERFACE cxx_std_17)

# ---------------------------------------------------------------- device ---
if(PORTEX_DEVICE STREQUAL "CUDA")
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_compile_definitions(portex INTERFACE PORTEX_ENABLE_CUDA)
  target_compile_features(portex INTERFACE cuda_std_17)
  target_link_libraries(portex INTERFACE CUDA::cudart)
  # __host__ __device__ lambdas need --extended-lambda with nvcc (clang
  # supports them natively).
  target_compile_options(portex INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVIDIA>>:--extended-lambda>)
elseif(PORTEX_DEVICE STREQUAL "HIP")
  enable_language(HIP)
  find_package(hip REQUIRED)
  target_compile_definitions(portex INTERFACE PORTEX_ENABLE_HIP)
  target_compile_features(portex INTERFACE hip_std_17)
  target_link_libraries(portex INTERFACE hip::host)
elseif(NOT PORTEX_DEVICE STREQUAL "NONE")
  message(FATAL_ERROR "PORTEX_DEVICE must be NONE, CUDA or HIP (got '${PORTEX_DEVICE}')")
endif()

# ---------------------------------------------------------------- OpenMP ---
if(PORTEX_ENABLE_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  target_compile_definitions(portex INTERFACE PORTEX_ENABLE_OPENMP)
  target_link_libraries(portex INTERFACE OpenMP::OpenMP_CXX)
  # OpenMP::OpenMP_CXX only adds flags to CXX sources; device sources need
  # them for their host pass, otherwise config.hpp stops with an #error.
  separate_arguments(_portex_omp_flags NATIVE_COMMAND "${OpenMP_CXX_FLAGS}")
  foreach(_f IN LISTS _portex_omp_flags)
    target_compile_options(portex INTERFACE
      $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVIDIA>>:-Xcompiler=${_f}>
      $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:Clang>>:${_f}>
      $<$<COMPILE_LANGUAGE:HIP>:${_f}>)
  endforeach()
endif()

# ------------------------------------------------------------------- MPI ---
if(PORTEX_ENABLE_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
  target_compile_definitions(portex INTERFACE PORTEX_ENABLE_MPI)
  target_link_libraries(portex INTERFACE MPI::MPI_CXX)
endif()

# ------------------------------------------------------------------ MOAB ---
if(PORTEX_ENABLE_MOAB)
  # MOABConfig.cmake (MOAB 5.x) sets MOAB_INCLUDE_DIRS, MOAB_LIBRARY_DIRS and
  # MOAB_LIBS ("-lMOAB"); it defines no imported target, so make one.
  find_package(MOAB REQUIRED)
  find_library(PORTEX_MOAB_LIBRARY NAMES MOAB HINTS ${MOAB_LIBRARY_DIRS} NO_DEFAULT_PATH)
  if(NOT PORTEX_MOAB_LIBRARY)
    message(FATAL_ERROR "libMOAB not found in MOAB_LIBRARY_DIRS='${MOAB_LIBRARY_DIRS}'")
  endif()
  if(NOT TARGET portex::moab)
    add_library(portex::moab UNKNOWN IMPORTED)
    set_target_properties(portex::moab PROPERTIES
      IMPORTED_LOCATION "${PORTEX_MOAB_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${MOAB_INCLUDE_DIRS}")
  endif()
  target_compile_definitions(portex INTERFACE PORTEX_ENABLE_MOAB)
  # Build tree only: installed consumers recreate portex::moab in portexConfig.
  target_link_libraries(portex INTERFACE $<BUILD_INTERFACE:portex::moab>)
  message(STATUS "portex: MOAB ${PORTEX_MOAB_LIBRARY} (MPI=${MOAB_USE_MPI}, HDF5=${MOAB_USE_HDF5})")
endif()

if(PORTEX_BOUNDS_CHECK)
  target_compile_definitions(portex INTERFACE PORTEX_BOUNDS_CHECK)
endif()

message(STATUS "portex ${PROJECT_VERSION}: device=${PORTEX_DEVICE} openmp=${PORTEX_ENABLE_OPENMP} "
               "mpi=${PORTEX_ENABLE_MPI} moab=${PORTEX_ENABLE_MOAB}")

# ------------------------------------------------------ tests / examples ---
if(PORTEX_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
if(PORTEX_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

# --------------------------------------------------------------- install ---
install(TARGETS portex EXPORT portexTargets)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
set(PORTEX_CMAKE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/portex)
install(EXPORT portexTargets NAMESPACE portex:: DESTINATION ${PORTEX_CMAKE_DIR})
configure_package_config_file(cmake/portexConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/portexConfig.cmake INSTALL_DESTINATION ${PORTEX_CMAKE_DIR})
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/portexConfigVersion.cmake
  COMPATIBILITY SameMinorVersion ARCH_INDEPENDENT)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/portexConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/portexConfigVersion.cmake
  cmake/PortexHelpers.cmake
  DESTINATION ${PORTEX_CMAKE_DIR})
