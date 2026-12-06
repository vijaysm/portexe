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

# Optional: validate the .vtu written by the mesh test with VTK's own reader.
set(PORTEX_VTK_PYTHON "" CACHE FILEPATH "Python interpreter with the vtk module (optional)")
if(PORTEX_VTK_PYTHON)
  add_test(NAME vtu_with_vtk
           COMMAND ${PORTEX_VTK_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/check_vtu.py
                   ${CMAKE_CURRENT_BINARY_DIR}/portex_test_out.vtu
                   ${CMAKE_CURRENT_BINARY_DIR}/portex_test_out.txt)
  set_tests_properties(vtu_with_vtk PROPERTIES DEPENDS mesh)
endif()

