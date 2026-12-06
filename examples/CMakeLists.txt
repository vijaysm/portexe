add_executable(mesh_roundtrip mesh_roundtrip.cpp)
portex_device_sources(mesh_roundtrip.cpp)
target_link_libraries(mesh_roundtrip PRIVATE portex::portex)

if(PORTEX_BUILD_TESTS)
  add_test(NAME example_mesh_roundtrip COMMAND mesh_roundtrip
           WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
endif()

if(PORTEX_ENABLE_MPI)
  add_executable(mpi_smoothing mpi_smoothing.cpp)
  portex_device_sources(mpi_smoothing.cpp)
  target_link_libraries(mpi_smoothing PRIVATE portex::portex)
  if(PORTEX_BUILD_TESTS)
    # Smoke test at every rank count with a timeout: a mismatched collective
    # shows up as a hang, which TIMEOUT turns into a failure.
    foreach(np RANGE 1 ${PORTEX_TEST_MAX_RANKS})
      add_test(NAME example_mpi_smoothing_np${np}
               COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
                       $<TARGET_FILE:mpi_smoothing> ${MPIEXEC_POSTFLAGS} 64 48 20 smoke_np${np}
               WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
      set_tests_properties(example_mpi_smoothing_np${np} PROPERTIES PROCESSORS ${np} TIMEOUT 60)
    endforeach()
  endif()
endif()

