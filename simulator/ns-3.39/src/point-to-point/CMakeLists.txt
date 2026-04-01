set(mpi_sources)
set(mpi_headers)
set(mpi_libraries)

# Use direct Torch library paths with proper linking
set(torch_link_libs
  /mnt/scratch/jooertli/libtorch/lib/libtorch.so
  /mnt/scratch/jooertli/libtorch/lib/libtorch_cpu.so
  /mnt/scratch/jooertli/libtorch/lib/libc10.so
  /mnt/scratch/jooertli/libtorch/lib/libtorch_global_deps.so
)

# Add Torch include directories directly to compiler flags
add_compile_options(
  -I/mnt/scratch/jooertli/libtorch/include
  -I/mnt/scratch/jooertli/libtorch/include/torch/csrc/api/include
)

if(${ENABLE_MPI})
  set(mpi_sources
      model/point-to-point-remote-channel.cc
  )
  set(mpi_headers
      model/point-to-point-remote-channel.h
  )
  set(mpi_libraries
      ${libmpi}
      ${MPI_CXX_LIBRARIES}
  )
endif()

build_lib(
  LIBNAME point-to-point
  SOURCE_FILES
    ${mpi_sources}
    helper/point-to-point-helper.cc
    model/point-to-point-channel.cc
    model/point-to-point-net-device.cc
    model/ppp-header.cc
    model/cn-header.cc
    model/pause-header.cc
    model/pint.cc
    model/qbb-channel.cc
    model/qbb-header.cc
    model/qbb-net-device.cc
    model/qbb-remote-channel.cc
    model/rdma-driver.cc
    model/rdma-hw.cc
    model/rdma-queue-pair.cc
    model/switch-mmu.cc
    model/switch-node.cc
    helper/qbb-helper.cc
    model/ml_inference.cc
  HEADER_FILES
    ${mpi_headers}
    helper/point-to-point-helper.h
    model/point-to-point-channel.h
    model/point-to-point-net-device.h
    model/ppp-header.h
    model/cn-header.h
    model/pause-header.h
    model/pint.h
    model/qbb-channel.h
    model/qbb-header.h
    model/qbb-net-device.h
    model/qbb-remote-channel.h
    model/rdma-driver.h
    model/rdma-hw.h
    model/rdma-queue-pair.h
    model/switch-mmu.h
    model/switch-node.h
    model/trace-format.h
    helper/qbb-helper.h
    helper/sim-setting.h
    model/ml_inference.h
  LIBRARIES_TO_LINK ${libnetwork}
                    ${mpi_libraries}
                    ${internet}
  TEST_SOURCES test/point-to-point-test.cc
)

# Apply linker options only to this target to ensure Torch libraries are fully linked
target_link_options(${libpoint-to-point} PRIVATE -Wl,--no-as-needed)

# Explicitly link Torch libraries to ensure symbols are resolved
target_link_libraries(${libpoint-to-point} PRIVATE ${torch_link_libs})

# Set runtime path for Torch library
set_target_properties(${libpoint-to-point} PROPERTIES
    BUILD_RPATH "/mnt/scratch/jooertli/libtorch/lib"
)