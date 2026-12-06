add_executable(mesh_roundtrip mesh_roundtrip.cpp)
portex_device_sources(mesh_roundtrip.cpp)
target_link_libraries(mesh_roundtrip PRIVATE portex::portex)

if(PORTEX_BUILD_TESTS)
  add_test(NAME example_mesh_roundtrip COMMAND mesh_roundtrip
           WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
endif()

