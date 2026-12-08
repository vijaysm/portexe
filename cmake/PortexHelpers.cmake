# portex_device_sources(<src>...)
#
# Compile the given sources with the device compiler when portex was built
# with a GPU backend, so that parallel_for / parallel_reduce_sum can launch
# kernels from them. No-op for PORTEX_DEVICE=NONE. Call it in the same
# directory that creates the target (source file properties are directory
# scoped in CMake).
function(portex_device_sources)
  if(PORTEX_DEVICE STREQUAL "CUDA")
    set_source_files_properties(${ARGN} PROPERTIES LANGUAGE CUDA)
  elseif(PORTEX_DEVICE STREQUAL "HIP")
    set_source_files_properties(${ARGN} PROPERTIES LANGUAGE HIP)
  endif()
endfunction()

# portex_make_moab_target()
#
# Create the imported target portex::moab after find_package(MOAB). MOAB 5.x
# ships a MOABConfig.cmake with no imported target: it sets MOAB_INCLUDE_DIRS,
# MOAB_LIBRARY_DIRS, MOAB_LIBS ("-lMOAB") and, for its own dependencies,
# MOAB_PACKAGE_LIBS. A shared libMOAB carries those dependencies itself; a
# static libMOAB.a does not, so they (and MPI, for an MPI build of MOAB) are
# attached as interface link libraries, which places them after libMOAB.a on
# the link line.
function(portex_make_moab_target)
  if(TARGET portex::moab)
    return()
  endif()
  find_library(PORTEX_MOAB_LIBRARY NAMES MOAB HINTS ${MOAB_LIBRARY_DIRS} NO_DEFAULT_PATH)
  if(NOT PORTEX_MOAB_LIBRARY)
    message(FATAL_ERROR "libMOAB not found in MOAB_LIBRARY_DIRS='${MOAB_LIBRARY_DIRS}'")
  endif()
  add_library(portex::moab UNKNOWN IMPORTED)
  set_target_properties(portex::moab PROPERTIES
    IMPORTED_LOCATION "${PORTEX_MOAB_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${MOAB_INCLUDE_DIRS}")
  if(PORTEX_MOAB_LIBRARY MATCHES "\\${CMAKE_STATIC_LIBRARY_SUFFIX}$")
    separate_arguments(_deps UNIX_COMMAND "${MOAB_PACKAGE_LIBS}")
    if(MOAB_USE_MPI)
      find_package(MPI REQUIRED COMPONENTS CXX)  # MPI_CXX also links libmpi
      list(APPEND _deps ${MPI_CXX_LIBRARIES})
    endif()
    set_property(TARGET portex::moab PROPERTY INTERFACE_LINK_LIBRARIES "${_deps}")
  endif()
endfunction()
