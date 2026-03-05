build_example(
  NAME rdma_simple
  SOURCE_FILES
    rdma_simple.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libinternet}
    ${libapplications}
    ${libflow-monitor}
)

build_example(
  NAME rdma_many_to_many
  SOURCE_FILES
    rdma_many_to_many.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)

build_example(
  NAME rdma_many_comp
  SOURCE_FILES
    rdma_many_comp.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
build_example(
  NAME rdma_simple_packet
  SOURCE_FILES
    rdma_simple_packet.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
build_example(
  NAME rdma_incast_packets
  SOURCE_FILES
    rdma_incast_packets.cc
  LIBRARIES_TO_LINK
    ${libpoint-to-point}
    ${libtraffic-control}
    ${libinternet}
    ${libapplications}
)
set_source_files_properties(cdf.c PROPERTIES SKIP_PRECOMPILE_HEADERS ON)