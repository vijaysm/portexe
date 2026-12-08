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

if(PORTEX_ENABLE_MOAB)
  add_executable(moab_gpu_query moab_gpu_query.cpp)
  portex_device_sources(moab_gpu_query.cpp)
  target_include_directories(moab_gpu_query PRIVATE ${PROJECT_SOURCE_DIR}/tests)  # moab_meshes.hpp
  target_link_libraries(moab_gpu_query PRIVATE portex::portex)
  if(PORTEX_BUILD_TESTS)
    add_test(NAME example_moab_gpu_query COMMAND moab_gpu_query
             WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    set_tests_properties(example_moab_gpu_query PROPERTIES TIMEOUT 120)

    # Device answers vs MOAB's API on real mesh files (MOAB's MeshFiles/
    # unittest; MOABConfig.cmake sets MOAB_MESH_DIR to it when MOAB was built
    # with its test meshes). One file per class: 1D; planar, spherical and
    # MPAS (padded polygons) 2D; tets, hexes, unmerged, mixed, warped and
    # Hex27 (corner nodes) 3D; partitioned files read whole.
    set(PORTEX_MOAB_MESH_DIR "${MOAB_MESH_DIR}" CACHE PATH "MOAB test mesh directory for --verify tests (optional)")
    if(PORTEX_MOAB_MESH_DIR AND IS_DIRECTORY "${PORTEX_MOAB_MESH_DIR}")
      foreach(f IN ITEMS circle_10.vtk 4k-tri-plane.vtk 3k-tri-sphere.vtk sphere_quads_20.vtk torus_tris_12.vtk
                         mpas.h5m wholeOcn.h5m mpas_p8.h5m globalmpas_deltri.h5m atm.h5m BedCrop2.h5m
                         surfrandomtris-4part.h5m 64bricks_12ktet.h5m 64bricks_512hex_256part.h5m tet_brick.vtk
                         16_unmerged_hex.h5m hexes_mixed.vtk hex01.vtk spectral.h5m mbtest1.g)
        if(EXISTS "${PORTEX_MOAB_MESH_DIR}/${f}")
          add_test(NAME moab_verify_${f} COMMAND moab_gpu_query --verify "${PORTEX_MOAB_MESH_DIR}/${f}" verify_${f}.h5m
                   WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
          set_tests_properties(moab_verify_${f} PROPERTIES TIMEOUT 300)
        endif()
      endforeach()
    endif()
  endif()
endif()

# Partitioned MOAB mesh, one device per rank, halo exchange, checked against
# a serial run and MOAB (needs an MPI build of MOAB).
if(PORTEX_ENABLE_MOAB AND PORTEX_ENABLE_MPI AND MOAB_USE_MPI)
  add_executable(moab_mpi_halo moab_mpi_halo.cpp)
  portex_device_sources(moab_mpi_halo.cpp)
  target_include_directories(moab_mpi_halo PRIVATE ${PROJECT_SOURCE_DIR}/tests)  # moab_verify.hpp
  target_link_libraries(moab_mpi_halo PRIVATE portex::portex)
  # Partitioned files from MOAB's test meshes, 1..PORTEX_TEST_MAX_RANKS
  # ranks: MPAS (8 parts, and padded polygons), 256 part hexes, tets, Hex27,
  # and a 2 part file (ranks beyond 2 hold no elements).
  if(PORTEX_BUILD_TESTS AND PORTEX_MOAB_MESH_DIR AND IS_DIRECTORY "${PORTEX_MOAB_MESH_DIR}")
    foreach(f IN ITEMS mpas_p8.h5m mpas.h5m 64bricks_512hex_256part.h5m 64bricks_12ktet.h5m spectral.h5m Homme_2pt.h5m)
      if(EXISTS "${PORTEX_MOAB_MESH_DIR}/${f}")
        foreach(np RANGE 1 ${PORTEX_TEST_MAX_RANKS})
          add_test(NAME moab_mpi_halo_${f}_np${np}
                   COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
                           $<TARGET_FILE:moab_mpi_halo> ${MPIEXEC_POSTFLAGS} "${PORTEX_MOAB_MESH_DIR}/${f}" 20
                   WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
          set_tests_properties(moab_mpi_halo_${f}_np${np} PROPERTIES PROCESSORS ${np} TIMEOUT 120)
        endforeach()
      endif()
    endforeach()
  endif()
endif()
