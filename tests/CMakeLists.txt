function(portex_add_test name)
  add_executable(${name} ${name}.cpp)
  portex_device_sources(${name}.cpp)
  target_link_libraries(${name} PRIVATE portex::portex)
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  if(PORTEX_WARNINGS_AS_ERRORS)
    target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Werror>)
  endif()
endfunction()

portex_add_test(test_core)
portex_add_test(test_mesh)
add_test(NAME core COMMAND test_core)
add_test(NAME mesh COMMAND test_mesh WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

if(PORTEX_ENABLE_MPI)
  portex_add_test(test_halo_mpi)
  set(PORTEX_TEST_MAX_RANKS 4 CACHE STRING "Largest rank count used by MPI tests")
  foreach(np RANGE 1 ${PORTEX_TEST_MAX_RANKS})
    add_test(NAME halo_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:test_halo_mpi> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(halo_np${np} PROPERTIES PROCESSORS ${np} TIMEOUT 120)
  endforeach()
endif()

# Optional: validate the .vtu written by the mesh test with VTK's own reader.
set(PORTEX_VTK_PYTHON "" CACHE FILEPATH "Python interpreter with the vtk module (optional)")
if(PORTEX_VTK_PYTHON)
  add_test(NAME vtu_with_vtk
           COMMAND ${PORTEX_VTK_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/check_vtu.py
                   ${CMAKE_CURRENT_BINARY_DIR}/portex_test_out.vtu
                   ${CMAKE_CURRENT_BINARY_DIR}/portex_test_out.txt)
  set_tests_properties(vtu_with_vtk PROPERTIES DEPENDS mesh)
endif()

if(PORTEX_ENABLE_MOAB)
  portex_add_test(test_moab)
  add_test(NAME moab COMMAND test_moab WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(moab PROPERTIES TIMEOUT 300)
endif()
