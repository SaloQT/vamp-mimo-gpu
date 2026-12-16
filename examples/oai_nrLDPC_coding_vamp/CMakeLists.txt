# SPDX-License-Identifier: MIT OR Apache-2.0 OR LGPL-3.0-or-later
cmake_minimum_required(VERSION 3.16)
project(nrLDPC_coding_vamp C)

set(VAMP_MIMO_DIR "${CMAKE_CURRENT_LIST_DIR}/../.." CACHE PATH "Path to vamp-mimo-gpu repo root")
set(OAI_ROOT "" CACHE PATH "Path to OpenAirInterface openairinterface5g repo root (leave empty for standalone mock test)")

find_library(VAMP_MIMO_LIB
    NAMES vamp_mimo_gpu vamp_mimo_gpu.dll
    PATHS
        "${VAMP_MIMO_DIR}/target/release"
        "${VAMP_MIMO_DIR}/target/debug"
        "/usr/local/lib"
        "/usr/lib"
    REQUIRED
)

if (OAI_ROOT)
    # Build drop-in OpenAirInterface shared library `libldpc_vamp.so`
    add_library(ldpc_vamp SHARED nrLDPC_coding_vamp.c)
    target_include_directories(ldpc_vamp PRIVATE
        "${VAMP_MIMO_DIR}/include"
        "${OAI_ROOT}"
        "${OAI_ROOT}/openair1"
        "${OAI_ROOT}/openair1/PHY/CODING"
        "${OAI_ROOT}/common/utils"
    )
    target_link_libraries(ldpc_vamp PRIVATE "${VAMP_MIMO_LIB}")
    if (UNIX AND NOT APPLE)
        target_link_libraries(ldpc_vamp PRIVATE dl)
    endif()
    set_target_properties(ldpc_vamp PROPERTIES
        OUTPUT_NAME "ldpc_vamp"
        C_STANDARD 11
    )
else()
    # Standalone mock smoke test (compiles and runs against the real GPU without OAI installed)
    add_executable(test_oai_shim nrLDPC_coding_vamp.c test_oai_shim.c)
    target_compile_definitions(test_oai_shim PRIVATE VAMP_OAI_STANDALONE_MOCK=1)
    target_include_directories(test_oai_shim PRIVATE
        "${VAMP_MIMO_DIR}/include"
        "${CMAKE_CURRENT_LIST_DIR}"
    )
    target_link_libraries(test_oai_shim PRIVATE "${VAMP_MIMO_LIB}")
    set_target_properties(test_oai_shim PROPERTIES C_STANDARD 11)
endif()
