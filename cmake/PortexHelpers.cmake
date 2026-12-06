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
