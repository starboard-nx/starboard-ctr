# Native runtime of the SM3DL executables: the application host and audio libraries, the A32 runtime and its
# whole-function, mass and true AOT variants, typed gameplay, the A32 process, and their tests.
# Included from the root CMakeLists.txt, in its scope.

add_library(sm3dl_switch_loading_screen STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_switch_loading_screen.cpp
    tools/sm3dl/native_game_runtime/starboard_ui_i18n.cpp
)
target_include_directories(sm3dl_switch_loading_screen PUBLIC
    tools/sm3dl/native_game_runtime
    runtime/three_ds_recomp/include
)
target_include_directories(sm3dl_switch_loading_screen PRIVATE
    $<TARGET_PROPERTY:ImGui,INTERFACE_INCLUDE_DIRECTORIES>
)
target_compile_features(sm3dl_switch_loading_screen PUBLIC cxx_std_20)
sm3dl_target_defaults(sm3dl_switch_loading_screen NO_WARNING_OVERRIDE FOLDER Tools)

add_library(sm3dl_native_application_host STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_demo_host/sm3dl_demo_host_context.cpp
    tools/sm3dl/native_demo_host/sm3dl_demo_host_io.cpp
    tools/sm3dl/native_demo_host/sm3dl_demo_host_screenshot.cpp
    tools/sm3dl/native_demo_host/sm3dl_demo_host_window_timing.cpp
)
target_include_directories(sm3dl_native_application_host PUBLIC
    tools/sm3dl/native_demo_host
)
target_link_libraries(sm3dl_native_application_host PUBLIC
    three_ds_recomp_runtime
    sm3dl_switch_loading_screen
)
target_compile_options(sm3dl_native_application_host PRIVATE
    "${WARNING_OVERRIDE}")
sm3dl_target_defaults(sm3dl_native_application_host NO_WARNING_OVERRIDE FOLDER Tools)

# Screenshot PNGs (--screenshot frame.png): only the host io, without the runtime.
add_executable(sm3dl_demo_host_png_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_demo_host/sm3dl_demo_host_png_tests.cpp
    tools/sm3dl/native_demo_host/sm3dl_demo_host_io.cpp
)
target_compile_features(sm3dl_demo_host_png_tests PRIVATE cxx_std_20)
target_link_libraries(sm3dl_demo_host_png_tests PRIVATE nlohmann_json::nlohmann_json)
sm3dl_target_defaults(sm3dl_demo_host_png_tests NO_WARNING_OVERRIDE FOLDER Tests)

add_library(sm3dl_native_audio STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_host_audio_resampler.cpp
    tools/sm3dl/native_game_runtime/sm3dl_host_audio_stream.cpp
    tools/sm3dl/native_game_runtime/starboard_ui_sfx.cpp
)
target_include_directories(sm3dl_native_audio PUBLIC
    tools/sm3dl/native_game_runtime
)
sm3dl_target_defaults(sm3dl_native_audio FOLDER Tools)

set(SM3DL_PINNED_A32_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/native_a32_runtime/upstream")
set(SM3DL_A32_AOT_GENERATED_DIR
    "${CMAKE_BINARY_DIR}/sm3dl_a32_generated"
    CACHE PATH "Generated revision-pinned SM3DL A32 AOT shards")
set(SM3DL_WHOLE_AOT_GENERATED_DIR
    "${CMAKE_BINARY_DIR}/sm3dl_whole_aot_cpp"
    CACHE PATH "Generated whole-function SM3DL A32 C++ AOT shards")
set(SM3DL_WHOLE_AOT_PROGRAM
    "${CMAKE_BINARY_DIR}/sm3dl_whole_aot/aot_program.json"
    CACHE FILEPATH "Audited structural program consumed by whole-AOT codegen")
set(SM3DL_WHOLE_AOT_SELECTION ""
    CACHE FILEPATH "Byte-exact whole-AOT function selection")
set(SM3DL_WHOLE_AOT_CODE_BIN "" CACHE FILEPATH
    "Legally extracted code.bin used by the whole-AOT product audit")
set(SM3DL_WHOLE_AOT_EXHEADER "" CACHE FILEPATH
    "Legally extracted ExHeader used by the whole-AOT product audit")
set(SM3DL_WHOLE_AOT_PRODUCT_MANIFEST ""
    CACHE FILEPATH "Immutable whole-AOT product closure contract")
set(SM3DL_WHOLE_AOT_PREBUILT_LIBRARY
    "${CMAKE_BINARY_DIR}/sm3dl_native_whole_aot.lib"
    CACHE FILEPATH "Prebuilt whole-function SM3DL A32 AOT archive")
set(SM3DL_WHOLE_AOT_THINLTO_CACHE_DIR "" CACHE PATH
    "Persistent lld ThinLTO cache for whole-AOT consumer links")
option(SM3DL_REBUILD_WHOLE_AOT
    "Compile all generated whole-function AOT shards (expensive)" OFF)
option(SM3DL_REGENERATE_WHOLE_AOT
    "Regenerate whole-AOT C++ before compiling the shards" ON)
option(SM3DL_REQUIRE_WHOLE_AOT
    "Fail configuration when the whole-function AOT backend is unavailable" OFF)
option(SM3DL_WHOLE_AOT_PRODUCT_MODE
    "Require audited zero-residual whole-AOT execution" OFF)
option(SM3DL_DIRECT_AOT_PLUGIN
    "Consume title code from the stable Sm3dl direct-AOT plugin ABI" OFF)
set(SM3DL_WHOLE_AOT_MAX_PARALLEL_COMPILES "2" CACHE STRING
    "Maximum concurrent whole-AOT shard compilations")
set(SM3DL_WHOLE_AOT_SHARD_COUNT "256" CACHE STRING
    "Generated whole-AOT C++ shard count")
# affinity: shards by call affinity, computed from scratch on every generation
# (one function more or less in the selection moves ~30% of the shards).
# affinity-incremental: the same layout on the first generation; afterwards
# each existing function keeps its shard (see _affinity_incremental_buckets),
# so ccache hits the shards that did not change. The PGO .gcda files match
# the generated C++, so change the strategy only before a profile training.
set(SM3DL_WHOLE_AOT_SHARD_STRATEGY "affinity" CACHE STRING
    "Whole-AOT C++ shard strategy (affinity or affinity-incremental)")
set_property(CACHE SM3DL_WHOLE_AOT_SHARD_STRATEGY PROPERTY STRINGS
    affinity affinity-incremental)
# Shard compile time (measured at the commit that added these options): giant
# guest functions spend 50-65% of their time in sched1 and 15-45% in the RTL
# PRE/gcse passes. 0 / empty = the previous behavior (identical C++ and flags).
# PGO (GCC): the attribute changes neither the profile_id (mangled name) nor
# the line or CFG checksum of any function (compared in the .gcno/__gcov* of
# shards 003 and 007), so the .gcda files are valid with or without it. The
# "generate" build may mark every giant function (the final binary is not
# affected). In the "use" build, -fprofile-partial-training optimizes for speed
# the functions the training run did not execute, so mark only the cold ones:
# pass the list of hot functions in SM3DL_WHOLE_AOT_HOT_FUNCTIONS (the executed
# functions come out byte for byte identical).
set(SM3DL_WHOLE_AOT_GIANT_FUNCTION_INSTRUCTIONS "0" CACHE STRING
    "Marks functions with >= N guest instructions (except hot ones) as no sched1/gcse-after-reload; 0 disables")
set(SM3DL_WHOLE_AOT_HOT_FUNCTIONS "" CACHE FILEPATH
    "Optional list of hot functions that always keep every optimization")
set(SM3DL_WHOLE_AOT_GCSE_MEMORY_KB "" CACHE STRING
    "--param=max-gcse-memory for the shards (GCC); only giant functions skip the RTL PRE; empty = GCC default")
set(SM3DL_WHOLE_AOT_COLD_OPT_LEVEL "" CACHE STRING
    "Fast compile tier for cold whole-AOT shards (empty/none, Og, O1, Os, O0)")
set(SM3DL_WHOLE_AOT_COLD_SHARD_START "" CACHE STRING
    "First cold shard index (empty: read hot_shards from whole_aot_cpp_manifest.json)")
option(SM3DL_WHOLE_AOT_PCH
    "Use a precompiled header for generated whole-AOT C++ shards" OFF)
option(SM3DL_WHOLE_AOT_THINLTO
    "Compile and link the whole-AOT archive with LLVM ThinLTO" OFF)
set(SM3DL_WHOLE_AOT_PROFILE_MODE "none" CACHE STRING
    "Whole-AOT profile mode: none, generate, use, or sample-use (LLVM); none, generate or use (GCC)")
set_property(CACHE SM3DL_WHOLE_AOT_PROFILE_MODE PROPERTY STRINGS
    none generate use sample-use)
set(SM3DL_WHOLE_AOT_PROFILE_FILE "" CACHE FILEPATH
    "LLVM indexed or sample profile consumed by whole-AOT profile-use; with GCC, the directory holding the .gcda files")
set(SM3DL_WHOLE_AOT_GCC_PROFILE_RUNTIME_DIR "sdmc:/switch/sm3dl/pgo" CACHE STRING
    "GCC profile-generate: directory the instrumented program writes its .gcda files to")
# Compiles out the per-call statistics of the generated code (SM3DL_AOT_STAT:
# direct/indirect/resolved-indirect call counters, reported only in the host
# summary JSON). Guest state, scheduling, block budget and the boot-status
# block-limit counter are unaffected.
if (SM3DL_WHOLE_AOT_PRODUCT_MODE)
    set(_sm3dl_whole_aot_lean_stats_default ON)
else()
    set(_sm3dl_whole_aot_lean_stats_default OFF)
endif()
option(SM3DL_WHOLE_AOT_LEAN_STATS
    "Compile out whole-AOT per-call statistics (summary-only counters)"
    ${_sm3dl_whole_aot_lean_stats_default})
option(SM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS
    "Generated blocks test for a block-entry hook. OFF for a title that installs none (three instructions less per block); the window then refuses to start a run that needs one (guest profiler, block trace, SM3DL hooks)"
    ON)
option(SM3DL_WHOLE_AOT_ASM_DEBUG
    "Keep DWARF line info in the generated .S shards (-g; off: -g0, about 40% less assembly time)" OFF)
option(SM3DL_WHOLE_AOT_NATIVE_VFP_AARCH64
    "Regenerate whole-AOT C++ with native AArch64 VFP (generate_whole_aot_cpp.py --native-vfp-aarch64)" OFF)
set(SM3DL_WHOLE_AOT_ORDER_FILE "" CACHE FILEPATH
    "Optional linker symbol order file for the final whole-AOT consumer")
if (SM3DL_WHOLE_AOT_PRODUCT_MODE AND NOT SM3DL_DIRECT_AOT_PLUGIN)
    set(SM3DL_REQUIRE_WHOLE_AOT ON CACHE BOOL
        "Fail configuration when the whole-function AOT backend is unavailable"
        FORCE)
endif()
set(SM3DL_MASS_AOT_GENERATED_DIR "" CACHE PATH
    "Generated mass-direct SM3DL C++ metadata directory")
set(SM3DL_MASS_AOT_PREBUILT_LIBRARY "" CACHE FILEPATH
    "Prebuilt mass-direct SM3DL C++ ThinLTO archive")
add_library(sm3dl_native_a32_runtime STATIC EXCLUDE_FROM_ALL
    ${SM3DL_PINNED_A32_ROOT}/recomp/a32_core.cpp
    ${SM3DL_PINNED_A32_ROOT}/recomp/a32_core_alu.cpp
    ${SM3DL_PINNED_A32_ROOT}/recomp/a32_core_memory.cpp
    ${SM3DL_PINNED_A32_ROOT}/recomp/a32_runtime.cpp
    ${SM3DL_PINNED_A32_ROOT}/recomp/a32_vfp_binary64.cpp
    tools/sm3dl/native_a32_runtime/mass_cpp/recomp/a32_direct_runtime.cpp
    tools/sm3dl/native_a32_runtime/sm3dl_native_a32_vfp_ops.cpp
    ${SM3DL_PINNED_A32_ROOT}/recomp/a32_vfp_transport.cpp
)
target_include_directories(sm3dl_native_a32_runtime PUBLIC
    ${SM3DL_PINNED_A32_ROOT}
    ${SM3DL_PINNED_A32_ROOT}/recomp
    tools/sm3dl/native_a32_runtime
    tools/sm3dl/native_a32_runtime/mass_cpp
)
target_compile_options(sm3dl_native_a32_runtime PRIVATE "${WARNING_OVERRIDE}")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    target_compile_options(sm3dl_native_a32_runtime PRIVATE
        $<$<CONFIG:RelWithDebInfo>:/Ob2>)
    target_compile_definitions(sm3dl_native_a32_runtime PRIVATE NOMINMAX)
    set_property(TARGET sm3dl_native_a32_runtime PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_property(TARGET sm3dl_native_a32_runtime PROPERTY FOLDER Tools)

if(SM3DL_WHOLE_AOT_PRODUCT_MODE)
    # The generated product still uses the guest-state and exact VFP ABI as
    # data contracts.  Keep those helpers separate so the decoded A32 core,
    # direct runtime, and interpreter cannot enter a whole-AOT product link.
    add_library(sm3dl_whole_aot_architecture_support STATIC EXCLUDE_FROM_ALL
        ${SM3DL_PINNED_A32_ROOT}/recomp/a32_vfp_binary64.cpp
        tools/sm3dl/native_a32_runtime/sm3dl_native_a32_vfp_ops.cpp
        ${SM3DL_PINNED_A32_ROOT}/recomp/a32_vfp_transport.cpp)
    target_include_directories(sm3dl_whole_aot_architecture_support PUBLIC
        ${SM3DL_PINNED_A32_ROOT}
        ${SM3DL_PINNED_A32_ROOT}/recomp
        tools/sm3dl/native_a32_runtime
        tools/sm3dl/native_a32_runtime/mass_cpp)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(sm3dl_whole_aot_architecture_support PRIVATE
            -O2 -fno-fast-math -ffp-contract=off -fno-rtti)
    endif()
    set_property(TARGET sm3dl_whole_aot_architecture_support PROPERTY
        FOLDER Tools)

    # Title-neutral support linked into the private whole-AOT plugin produced
    # by Forge.  Keep this boundary narrow: generated title code needs only
    # the exact guest-memory and VFP semantics, never the host/game runtime.
    include(tools/sm3dl_release/cmake/TitleSupport.cmake)
    sm3dl_add_title_support("${CMAKE_CURRENT_SOURCE_DIR}" "${SM3DL_PINNED_A32_ROOT}")
    target_compile_options(sm3dl_title_whole_aot_support PRIVATE
        "${WARNING_OVERRIDE}")
endif()

set(_sm3dl_a32_generated_header
    "${SM3DL_A32_AOT_GENERATED_DIR}/sm3dl_a32_generated.h")
set(_sm3dl_a32_generated_registry
    "${SM3DL_A32_AOT_GENERATED_DIR}/registry.cpp")
set(_sm3dl_a32_generated_true_aot_header
    "${SM3DL_A32_AOT_GENERATED_DIR}/sm3dl_a32_true_aot_generated.h")
set(_sm3dl_a32_generated_true_aot_source
    "${SM3DL_A32_AOT_GENERATED_DIR}/sm3dl_a32_true_aot_generated.cpp")
if (EXISTS "${_sm3dl_a32_generated_header}" AND
    EXISTS "${_sm3dl_a32_generated_registry}" AND
    EXISTS "${_sm3dl_a32_generated_true_aot_header}" AND
    EXISTS "${_sm3dl_a32_generated_true_aot_source}")
    file(GLOB _sm3dl_a32_generated_shards CONFIGURE_DEPENDS
        "${SM3DL_A32_AOT_GENERATED_DIR}/shard_*.cpp")
    add_library(sm3dl_native_a32_aot STATIC EXCLUDE_FROM_ALL
        ${_sm3dl_a32_generated_header}
        ${_sm3dl_a32_generated_registry}
        ${_sm3dl_a32_generated_true_aot_header}
        ${_sm3dl_a32_generated_true_aot_source}
        ${_sm3dl_a32_generated_shards}
    )
    target_include_directories(sm3dl_native_a32_aot PUBLIC
        ${SM3DL_PINNED_A32_ROOT}
        ${SM3DL_A32_AOT_GENERATED_DIR}
    )
    target_link_libraries(sm3dl_native_a32_aot PUBLIC
        sm3dl_native_a32_runtime)
    sm3dl_target_defaults(sm3dl_native_a32_aot FOLDER Tools)
endif()

add_executable(sm3dl_native_a32_runtime_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_a32_runtime/sm3dl_native_a32_runtime_tests.cpp
)
target_link_libraries(sm3dl_native_a32_runtime_tests PRIVATE
    sm3dl_native_a32_runtime)
sm3dl_target_defaults(sm3dl_native_a32_runtime_tests FOLDER Tests)

add_executable(sm3dl_native_a32_vfp_fast_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_a32_runtime/sm3dl_native_a32_vfp_fast_tests.cpp
)
target_link_libraries(sm3dl_native_a32_vfp_fast_tests PRIVATE
    sm3dl_native_a32_runtime)
# Strict IEEE arithmetic for the reference side: /fp:strict (MSVC), -ffp-model=strict (Clang);
# GCC has no -ffp-model, the same as -fno-fast-math -ffp-contract=off there.
target_compile_options(sm3dl_native_a32_vfp_fast_tests PRIVATE "${WARNING_OVERRIDE}"
    $<IF:$<CXX_COMPILER_FRONTEND_VARIANT:MSVC>,/fp:strict,$<IF:$<CXX_COMPILER_ID:GNU>,-fno-fast-math;-ffp-contract=off,-ffp-model=strict>>)
sm3dl_target_defaults(sm3dl_native_a32_vfp_fast_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Native AArch64 VFP (whole_aot_cpp.py --native-vfp-aarch64) against the
# software implementation. Meaningful on AArch64 hosts (or qemu-aarch64);
# elsewhere it checks the software fallbacks.
add_executable(sm3dl_native_a32_vfp_aarch64_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_a32_runtime/sm3dl_native_a32_vfp_aarch64_tests.cpp
)
target_link_libraries(sm3dl_native_a32_vfp_aarch64_tests PRIVATE
    sm3dl_native_a32_runtime)
target_compile_options(sm3dl_native_a32_vfp_aarch64_tests PRIVATE "${WARNING_OVERRIDE}"
    $<IF:$<CXX_COMPILER_FRONTEND_VARIANT:MSVC>,/fp:strict,-ffp-contract=off>)
sm3dl_target_defaults(sm3dl_native_a32_vfp_aarch64_tests NO_WARNING_OVERRIDE FOLDER Tests)

add_executable(pica_gi_geometry_tests EXCLUDE_FROM_ALL
    runtime/three_ds_recomp/tests/pica_gi_geometry_tests.cpp
    runtime/three_ds_recomp/src/fast/renderer3ds/pica_gi_geometry.cpp
)
target_include_directories(pica_gi_geometry_tests PRIVATE
    runtime/three_ds_recomp/include)
target_compile_features(pica_gi_geometry_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(pica_gi_geometry_tests NO_WARNING_OVERRIDE FOLDER Tests)

add_executable(pica_fragment_lighting_memo_tests EXCLUDE_FROM_ALL
    runtime/three_ds_recomp/tests/pica_fragment_lighting_memo_tests.cpp
    runtime/three_ds_recomp/src/fast/sm3dl/pica_fragment_lighting.cpp
)
target_include_directories(pica_fragment_lighting_memo_tests PRIVATE
    runtime/three_ds_recomp/include)
target_compile_features(pica_fragment_lighting_memo_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(pica_fragment_lighting_memo_tests NO_WARNING_OVERRIDE FOLDER Tests)

if (NOT TARGET nlohmann_json::nlohmann_json)
    find_package(nlohmann_json REQUIRED)
endif()

# Thumb interpreter (ARMv6K) against qemu-arm reference vectors recorded by
# ctr_thumb_vectors.py, plus hand-written interworking cases.
add_executable(ctr_thumb_interpreter_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/ctr_thumb_interpreter.cpp
    tools/sm3dl/native_game_runtime/ctr_thumb_interpreter_tests.cpp
)
target_include_directories(ctr_thumb_interpreter_tests PRIVATE tools/sm3dl/native_game_runtime)
target_link_libraries(ctr_thumb_interpreter_tests PRIVATE
    sm3dl_native_a32_runtime nlohmann_json::nlohmann_json)
target_compile_definitions(ctr_thumb_interpreter_tests PRIVATE
    CTR_THUMB_VECTORS="${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/native_game_runtime/ctr_thumb_vectors.json")
sm3dl_target_defaults(ctr_thumb_interpreter_tests FOLDER Tests)

add_library(sm3dl_native_a32_process_core STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/ctr_thumb_interpreter.cpp
    tools/sm3dl/native_game_runtime/sm3dl_gameplay_time.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_memory.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_process.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_registry.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_owner_call_adapter.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_mass_aot.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_true_aot_blocks.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_whole_aot_runtime.cpp
)
target_include_directories(sm3dl_native_a32_process_core PUBLIC
    tools/sm3dl/native_game_runtime
)
target_link_libraries(sm3dl_native_a32_process_core PUBLIC
    nlohmann_json::nlohmann_json)
target_compile_options(sm3dl_native_a32_process_core PRIVATE "${WARNING_OVERRIDE}")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    target_compile_options(sm3dl_native_a32_process_core PRIVATE
        $<$<CONFIG:RelWithDebInfo>:/Ob2>)
    target_compile_definitions(sm3dl_native_a32_process_core PRIVATE NOMINMAX)
    set_property(TARGET sm3dl_native_a32_process_core PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_property(TARGET sm3dl_native_a32_process_core PROPERTY FOLDER Tools)

add_library(sm3dl_native_a32_process STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_compiled_functions.cpp
)
target_include_directories(sm3dl_native_a32_process PUBLIC
    tools/sm3dl/native_game_runtime
)
target_link_libraries(sm3dl_native_a32_process PUBLIC
    sm3dl_native_a32_process_core
    nlohmann_json::nlohmann_json)
if(SM3DL_WHOLE_AOT_PRODUCT_MODE)
    if(SM3DL_DIRECT_AOT_PLUGIN)
        target_sources(sm3dl_native_a32_process PRIVATE
            tools/sm3dl/native_game_runtime/sm3dl_native_direct_aot.cpp
            tools/sm3dl/native_game_runtime/sm3dl_native_guest_overrides.cpp)
        if(CMAKE_SYSTEM_NAME STREQUAL "NintendoSwitch")
            target_sources(sm3dl_native_a32_process PRIVATE
                tools/sm3dl/native_game_runtime/sm3dl_switch_elf_loader.cpp
                tools/sm3dl/native_game_runtime/sm3dl_whole_aot_asm_helpers.cpp)
            target_include_directories(sm3dl_native_a32_process PRIVATE
                tools/sm3dl/native_a32_runtime)
            set_source_files_properties(
                tools/sm3dl/native_game_runtime/sm3dl_whole_aot_asm_helpers.cpp
                PROPERTIES COMPILE_OPTIONS "-O3;-fno-fast-math;-ffp-contract=off")
            target_compile_definitions(sm3dl_native_a32_process PRIVATE
                SM3DL_SWITCH_DYNAMIC_TITLE_PLUGIN=1)
        endif()
        set(_sm3dl_plugin_dl_libs ${CMAKE_DL_LIBS})
        if(CMAKE_SYSTEM_NAME STREQUAL "NintendoSwitch")
            set(_sm3dl_plugin_dl_libs "")
        endif()
        target_link_libraries(sm3dl_native_a32_process_core PUBLIC
            sm3dl_native_a32_runtime ${_sm3dl_plugin_dl_libs})
        target_link_libraries(sm3dl_native_a32_process PUBLIC
            sm3dl_native_a32_runtime ${_sm3dl_plugin_dl_libs})
        unset(_sm3dl_plugin_dl_libs)
        target_compile_definitions(sm3dl_native_a32_process_core PRIVATE
            SM3DL_WHOLE_AOT_PRODUCT_MODE=1)
        target_compile_definitions(sm3dl_native_a32_process PRIVATE
            SM3DL_NATIVE_DIRECT_AOT_PLUGIN=1
            SM3DL_NATIVE_GENERATED_WHOLE_AOT=1
            SM3DL_WHOLE_AOT_PRODUCT_MODE=1)
    else()
        target_sources(sm3dl_native_a32_process PRIVATE
            tools/sm3dl/native_game_runtime/sm3dl_memory_bus_abi.cpp)
        target_link_libraries(sm3dl_native_a32_process_core PUBLIC
            sm3dl_whole_aot_architecture_support)
        target_link_libraries(sm3dl_native_a32_process PUBLIC
            sm3dl_whole_aot_architecture_support)
    endif()
else()
    target_link_libraries(sm3dl_native_a32_process_core PUBLIC
        sm3dl_native_a32_runtime)
    target_link_libraries(sm3dl_native_a32_process PUBLIC
        sm3dl_native_a32_runtime)
endif()
if (TARGET sm3dl_native_a32_aot)
    foreach(_sm3dl_proc_tgt IN ITEMS sm3dl_native_a32_process_core sm3dl_native_a32_process)
        target_include_directories(${_sm3dl_proc_tgt} PRIVATE
            ${SM3DL_A32_AOT_GENERATED_DIR})
        target_compile_definitions(${_sm3dl_proc_tgt} PRIVATE
            SM3DL_NATIVE_GENERATED_TRUE_AOT=1)
    endforeach()
    unset(_sm3dl_proc_tgt)
endif()
set(_sm3dl_whole_aot_generated_header
    "${SM3DL_WHOLE_AOT_GENERATED_DIR}/sm3dl_whole_aot_generated.h")
set(_sm3dl_whole_aot_generated_source
    "${SM3DL_WHOLE_AOT_GENERATED_DIR}/sm3dl_whole_aot_generated.cpp")
set(_sm3dl_whole_aot_generated_manifest
    "${SM3DL_WHOLE_AOT_GENERATED_DIR}/whole_aot_cpp_manifest.json")
if (SM3DL_WHOLE_AOT_PRODUCT_MODE AND NOT SM3DL_DIRECT_AOT_PLUGIN)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    foreach(_sm3dl_product_input IN ITEMS
            "${SM3DL_WHOLE_AOT_PROGRAM}"
            "${SM3DL_WHOLE_AOT_SELECTION}"
            "${SM3DL_WHOLE_AOT_CODE_BIN}"
            "${SM3DL_WHOLE_AOT_EXHEADER}"
            "${SM3DL_WHOLE_AOT_PRODUCT_MANIFEST}"
            "${_sm3dl_whole_aot_generated_manifest}")
        if (NOT EXISTS "${_sm3dl_product_input}")
            message(FATAL_ERROR
                "Whole-AOT product input does not exist: ${_sm3dl_product_input}. "
                "Run prepare_whole_aot_product.py before configuring.")
        endif()
    endforeach()
    execute_process(
        COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/native_a32_runtime/audit_whole_aot_product.py"
            --manifest "${SM3DL_WHOLE_AOT_PRODUCT_MANIFEST}"
            --program "${SM3DL_WHOLE_AOT_PROGRAM}"
            --selection "${SM3DL_WHOLE_AOT_SELECTION}"
            --code "${SM3DL_WHOLE_AOT_CODE_BIN}"
            --exheader "${SM3DL_WHOLE_AOT_EXHEADER}"
            --generated-manifest "${_sm3dl_whole_aot_generated_manifest}"
            --skip-generated-file-hashes
        RESULT_VARIABLE _sm3dl_product_audit_result
        OUTPUT_VARIABLE _sm3dl_product_audit_output
        ERROR_VARIABLE _sm3dl_product_audit_error)
    if (NOT _sm3dl_product_audit_result EQUAL 0)
        message(FATAL_ERROR
            "Whole-AOT product audit failed during configure:\n"
            "${_sm3dl_product_audit_output}${_sm3dl_product_audit_error}")
    endif()
endif()
if (EXISTS "${_sm3dl_whole_aot_generated_header}" AND
    EXISTS "${_sm3dl_whole_aot_generated_source}")
    if (SM3DL_REBUILD_WHOLE_AOT)
        file(GLOB _sm3dl_whole_aot_generated_shards CONFIGURE_DEPENDS
            "${SM3DL_WHOLE_AOT_GENERATED_DIR}/sm3dl_whole_aot_shard_*.cpp")
        # Order generated shards largest-first so Ninja starts the heaviest
        # translation units first and avoids straggler tail idle cores.
        set(_sm3dl_shard_sized_entries)
        foreach(_sm3dl_shard_path IN LISTS _sm3dl_whole_aot_generated_shards)
            file(SIZE "${_sm3dl_shard_path}" _sm3dl_shard_bytes)
            string(LENGTH "${_sm3dl_shard_bytes}" _sm3dl_shard_len)
            math(EXPR _sm3dl_shard_pad "12 - ${_sm3dl_shard_len}")
            string(REPEAT "0" ${_sm3dl_shard_pad} _sm3dl_shard_zeros)
            list(APPEND _sm3dl_shard_sized_entries
                "${_sm3dl_shard_zeros}${_sm3dl_shard_bytes}|${_sm3dl_shard_path}")
        endforeach()
        list(SORT _sm3dl_shard_sized_entries ORDER DESCENDING)
        set(_sm3dl_whole_aot_generated_shards)
        foreach(_sm3dl_shard_entry IN LISTS _sm3dl_shard_sized_entries)
            string(REGEX REPLACE "^[0-9]+\\|" "" _sm3dl_shard_path "${_sm3dl_shard_entry}")
            list(APPEND _sm3dl_whole_aot_generated_shards "${_sm3dl_shard_path}")
        endforeach()
        unset(_sm3dl_shard_sized_entries)
        unset(_sm3dl_shard_path)
        unset(_sm3dl_shard_bytes)
        unset(_sm3dl_shard_len)
        unset(_sm3dl_shard_pad)
        unset(_sm3dl_shard_zeros)
        unset(_sm3dl_shard_entry)
        # Optional hot/cold shard split (disabled during profile-generate so
        # instrumentation covers all shards). Hot shards stay in
        # sm3dl_native_whole_aot with full -O3 + PGO; cold shards compile in an
        # OBJECT library at the requested fast tier with non-forced-inline helpers.
        string(REGEX REPLACE "^-" "" _sm3dl_cold_opt "${SM3DL_WHOLE_AOT_COLD_OPT_LEVEL}")
        set(_sm3dl_cold_start 0)
        if (_sm3dl_cold_opt AND NOT _sm3dl_cold_opt STREQUAL "none" AND
            NOT SM3DL_WHOLE_AOT_PROFILE_MODE STREQUAL "generate" AND NOT MSVC)
            if (NOT _sm3dl_cold_opt MATCHES "^(Og|O1|Os|O0)$")
                message(FATAL_ERROR
                    "Unsupported SM3DL_WHOLE_AOT_COLD_OPT_LEVEL=${SM3DL_WHOLE_AOT_COLD_OPT_LEVEL} "
                    "(expected empty, none, Og, O1, Os, or O0)")
            endif()
            if (NOT SM3DL_WHOLE_AOT_COLD_SHARD_START STREQUAL "")
                if (NOT SM3DL_WHOLE_AOT_COLD_SHARD_START MATCHES "^[0-9]+$")
                    message(FATAL_ERROR
                        "SM3DL_WHOLE_AOT_COLD_SHARD_START must be a non-negative integer")
                endif()
                set(_sm3dl_cold_start "${SM3DL_WHOLE_AOT_COLD_SHARD_START}")
            elseif (EXISTS "${_sm3dl_whole_aot_generated_manifest}")
                file(READ "${_sm3dl_whole_aot_generated_manifest}" _sm3dl_aot_manifest_json)
                string(JSON _sm3dl_manifest_hot_shards ERROR_VARIABLE _sm3dl_hot_shards_err
                    GET "${_sm3dl_aot_manifest_json}" hot_shards)
                if (NOT _sm3dl_hot_shards_err AND _sm3dl_manifest_hot_shards MATCHES "^[0-9]+$")
                    set(_sm3dl_cold_start "${_sm3dl_manifest_hot_shards}")
                    string(JSON _sm3dl_manifest_hot_entries_len ERROR_VARIABLE _sm3dl_hot_entries_err
                        LENGTH "${_sm3dl_aot_manifest_json}" hot_shard_entries)
                    if (NOT _sm3dl_hot_entries_err AND _sm3dl_manifest_hot_entries_len GREATER 0 AND
                        _sm3dl_manifest_hot_entries_len LESS _sm3dl_cold_start)
                        set(_sm3dl_cold_start "${_sm3dl_manifest_hot_entries_len}")
                    endif()
                endif()
            endif()
        endif()
        set(_sm3dl_whole_aot_hot_shards)
        set(_sm3dl_whole_aot_cold_shards)
        if (_sm3dl_cold_opt AND NOT _sm3dl_cold_opt STREQUAL "none" AND _sm3dl_cold_start GREATER 0)
            foreach(_sm3dl_shard_path IN LISTS _sm3dl_whole_aot_generated_shards)
                get_filename_component(_sm3dl_shard_name "${_sm3dl_shard_path}" NAME)
                if (_sm3dl_shard_name MATCHES "^sm3dl_whole_aot_shard_([0-9]+)\\.cpp$")
                    string(REGEX REPLACE "^0+([0-9])" "\\1" _sm3dl_shard_idx "${CMAKE_MATCH_1}")
                    if (_sm3dl_shard_idx LESS _sm3dl_cold_start)
                        list(APPEND _sm3dl_whole_aot_hot_shards "${_sm3dl_shard_path}")
                    else()
                        list(APPEND _sm3dl_whole_aot_cold_shards "${_sm3dl_shard_path}")
                    endif()
                else()
                    list(APPEND _sm3dl_whole_aot_hot_shards "${_sm3dl_shard_path}")
                endif()
            endforeach()
        else()
            set(_sm3dl_whole_aot_hot_shards ${_sm3dl_whole_aot_generated_shards})
        endif()
        set(_sm3dl_whole_aot_cold_objects)
        set(_sm3dl_whole_aot_internal_header
            "${SM3DL_WHOLE_AOT_GENERATED_DIR}/sm3dl_whole_aot_generated_internal.h")
        if (_sm3dl_whole_aot_cold_shards)
            list(LENGTH _sm3dl_whole_aot_hot_shards _sm3dl_hot_count)
            list(LENGTH _sm3dl_whole_aot_cold_shards _sm3dl_cold_count)
            message(STATUS
                "Whole-AOT tiered compilation: ${_sm3dl_hot_count} hot shards (-O3/PGO), "
                "${_sm3dl_cold_count} cold shards (-${_sm3dl_cold_opt}, non-forced-inline helpers)")
            add_library(sm3dl_native_whole_aot_cold OBJECT EXCLUDE_FROM_ALL
                ${_sm3dl_whole_aot_cold_shards})
            target_include_directories(sm3dl_native_whole_aot_cold PRIVATE
                ${SM3DL_WHOLE_AOT_GENERATED_DIR}
                tools/sm3dl/native_game_runtime
                ${SM3DL_PINNED_A32_ROOT}
                tools/sm3dl/native_a32_runtime)
            if (SM3DL_WHOLE_AOT_PRODUCT_MODE)
                target_link_libraries(sm3dl_native_whole_aot_cold PRIVATE
                    sm3dl_whole_aot_architecture_support
                    nlohmann_json::nlohmann_json)
            else()
                target_link_libraries(sm3dl_native_whole_aot_cold PRIVATE
                    sm3dl_native_a32_runtime
                    nlohmann_json::nlohmann_json)
            endif()
            target_compile_options(sm3dl_native_whole_aot_cold PRIVATE
                "${WARNING_OVERRIDE}"
                "-${_sm3dl_cold_opt}"
                -fno-inline-functions)
            if (CMAKE_SYSTEM_NAME STREQUAL "NintendoSwitch")
                target_compile_options(sm3dl_native_whole_aot_cold PRIVATE
                    -fno-fast-math -ffp-contract=off)
            endif()
            target_compile_definitions(sm3dl_native_whole_aot_cold PRIVATE
                SM3DL_AOT_HOT=inline
                SM3DL_AOT_COLD=)
            if (SM3DL_WHOLE_AOT_LEAN_STATS)
                target_compile_definitions(sm3dl_native_whole_aot_cold PRIVATE
                    SM3DL_WHOLE_AOT_LEAN_STATS=1)
            endif()
            if (NOT SM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS)
                target_compile_definitions(sm3dl_native_whole_aot_cold PRIVATE
                    SM3DL_WHOLE_AOT_NO_BLOCK_ENTRY_HOOKS=1)
            endif()
            if (SM3DL_WHOLE_AOT_PCH AND EXISTS "${_sm3dl_whole_aot_internal_header}")
                target_precompile_headers(sm3dl_native_whole_aot_cold PRIVATE
                    "${_sm3dl_whole_aot_internal_header}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/native_game_runtime/sm3dl_native_a32_memory.h"
                    <atomic>)
            endif()
            # The cold objects go into an archive of their own, linked after the main one. The static link
            # keeps the first copy it meets of an inline helper that is not inlined everywhere (WriteFastSlow,
            # ReadFastSlow, SetAdd, AddWithCarry, ShiftRegister, the VFP zero-aware helpers); the cold units'
            # copies are -Og, and in one archive CMake puts the cold objects before the hot shards, so the hot
            # code called the -Og copies (seen in the kit's tier-1 ELF, 2026-12-07). The main archive's
            # dispatch table references every shard, so every hot member is pulled before the cold archive.
            add_library(sm3dl_native_whole_aot_cold_lib STATIC EXCLUDE_FROM_ALL
                $<TARGET_OBJECTS:sm3dl_native_whole_aot_cold>)
            set_target_properties(sm3dl_native_whole_aot_cold_lib PROPERTIES LINKER_LANGUAGE CXX)
        endif()
        file(GLOB _sm3dl_whole_aot_asm_shards CONFIGURE_DEPENDS
            "${SM3DL_WHOLE_AOT_GENERATED_DIR}/sm3dl_whole_aot_shard_*.S")
        set(_sm3dl_whole_aot_asm_objects)
        if (_sm3dl_whole_aot_asm_shards)
            enable_language(ASM)
            list(LENGTH _sm3dl_whole_aot_asm_shards _sm3dl_asm_count)
            message(STATUS
                "Whole-AOT direct AArch64 assembly: ${_sm3dl_asm_count} .S shard(s)")
            add_library(sm3dl_native_whole_aot_asm OBJECT EXCLUDE_FROM_ALL
                ${_sm3dl_whole_aot_asm_shards}
                tools/sm3dl/native_game_runtime/sm3dl_whole_aot_asm_helpers.cpp)
            target_include_directories(sm3dl_native_whole_aot_asm PRIVATE
                ${SM3DL_WHOLE_AOT_GENERATED_DIR}
                tools/sm3dl/native_game_runtime
                ${SM3DL_PINNED_A32_ROOT}
                tools/sm3dl/native_a32_runtime)
            if (SM3DL_WHOLE_AOT_PRODUCT_MODE)
                target_link_libraries(sm3dl_native_whole_aot_asm PRIVATE
                    sm3dl_whole_aot_architecture_support
                    nlohmann_json::nlohmann_json)
            else()
                target_link_libraries(sm3dl_native_whole_aot_asm PRIVATE
                    sm3dl_native_a32_runtime
                    nlohmann_json::nlohmann_json)
            endif()
            target_compile_options(sm3dl_native_whole_aot_asm PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:${WARNING_OVERRIDE};-O3>)
            if (CMAKE_SYSTEM_NAME STREQUAL "NintendoSwitch")
                target_compile_options(sm3dl_native_whole_aot_asm PRIVATE
                    $<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math;-ffp-contract=off>)
            endif()
            # Release .S shards generated with --asm-no-block-entry-hooks --asm-lean-stats
            # contain zero C preprocessor directives; -x assembler bypasses cc1 completely.
            set(_sm3dl_asm_no_cpp FALSE)
            if (EXISTS "${SM3DL_WHOLE_AOT_GENERATED_DIR}/whole_aot_cpp_manifest.json")
                file(READ "${SM3DL_WHOLE_AOT_GENERATED_DIR}/whole_aot_cpp_manifest.json"
                    _sm3dl_asm_manifest_json)
                string(JSON _sm3dl_m_no_hooks ERROR_VARIABLE _sm3dl_mnh_err
                    GET "${_sm3dl_asm_manifest_json}" asm_no_block_entry_hooks)
                string(JSON _sm3dl_m_lean ERROR_VARIABLE _sm3dl_mln_err
                    GET "${_sm3dl_asm_manifest_json}" asm_lean_stats)
                if (NOT _sm3dl_mnh_err AND _sm3dl_m_no_hooks AND
                    NOT _sm3dl_mln_err AND _sm3dl_m_lean)
                    set(_sm3dl_asm_no_cpp TRUE)
                endif()
            endif()
            if (_sm3dl_asm_no_cpp)
                target_compile_options(sm3dl_native_whole_aot_asm PRIVATE
                    $<$<COMPILE_LANGUAGE:ASM>:-x;assembler>)
            endif()
            # The toolchain's CMAKE_ASM_FLAGS carry -g; the shards' DWARF line tables cost about 40% of their
            # assembly time and are not in the NRO. Function symbols (sm3dl_afast_<guest pc>) stay in the .elf.
            if (NOT SM3DL_WHOLE_AOT_ASM_DEBUG)
                target_compile_options(sm3dl_native_whole_aot_asm PRIVATE
                    $<$<COMPILE_LANGUAGE:ASM>:-g0>)
            endif()
            if (SM3DL_WHOLE_AOT_LEAN_STATS)
                target_compile_definitions(sm3dl_native_whole_aot_asm PRIVATE
                    SM3DL_WHOLE_AOT_LEAN_STATS=1)
            endif()
            if (NOT SM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS)
                target_compile_definitions(sm3dl_native_whole_aot_asm PRIVATE
                    SM3DL_WHOLE_AOT_NO_BLOCK_ENTRY_HOOKS=1)
            endif()
            set(_sm3dl_whole_aot_asm_objects $<TARGET_OBJECTS:sm3dl_native_whole_aot_asm>)
        endif()
        file(GLOB _sm3dl_whole_aot_obj_shards CONFIGURE_DEPENDS
            "${SM3DL_WHOLE_AOT_GENERATED_DIR}/sm3dl_whole_aot_shard_*.o")
        list(SORT _sm3dl_whole_aot_obj_shards)
        set(_sm3dl_whole_aot_obj_helpers_cpp)
        set(_sm3dl_direct_link_obj_shards OFF)
        if (_sm3dl_whole_aot_obj_shards)
            list(LENGTH _sm3dl_whole_aot_obj_shards _sm3dl_obj_count)
            message(STATUS
                "Whole-AOT pre-emitted ELF64 objects: ${_sm3dl_obj_count} .o shard(s)")
            set_source_files_properties(${_sm3dl_whole_aot_obj_shards} PROPERTIES
                EXTERNAL_OBJECT TRUE
                GENERATED TRUE)
            if (NOT _sm3dl_whole_aot_hot_shards AND NOT _sm3dl_whole_aot_cold_shards AND
                NOT _sm3dl_whole_aot_asm_shards)
                set(_sm3dl_direct_link_obj_shards ON)
                add_library(sm3dl_native_whole_aot_obj_helpers STATIC EXCLUDE_FROM_ALL
                    tools/sm3dl/native_game_runtime/sm3dl_whole_aot_asm_helpers.cpp)
                target_include_directories(sm3dl_native_whole_aot_obj_helpers PRIVATE
                    ${SM3DL_WHOLE_AOT_GENERATED_DIR}
                    tools/sm3dl/native_game_runtime
                    ${SM3DL_PINNED_A32_ROOT}
                    tools/sm3dl/native_a32_runtime)
                if (SM3DL_WHOLE_AOT_PRODUCT_MODE)
                    target_link_libraries(sm3dl_native_whole_aot_obj_helpers PRIVATE
                        sm3dl_whole_aot_architecture_support
                        nlohmann_json::nlohmann_json)
                else()
                    target_link_libraries(sm3dl_native_whole_aot_obj_helpers PRIVATE
                        sm3dl_native_a32_runtime
                        nlohmann_json::nlohmann_json)
                endif()
                target_compile_options(sm3dl_native_whole_aot_obj_helpers PRIVATE
                    "${WARNING_OVERRIDE}")
                if (CMAKE_SYSTEM_NAME STREQUAL "NintendoSwitch")
                    target_compile_options(sm3dl_native_whole_aot_obj_helpers PRIVATE
                        -fno-fast-math -ffp-contract=off)
                endif()
                target_compile_definitions(sm3dl_native_whole_aot_obj_helpers PRIVATE
                    SM3DL_NATIVE_GENERATED_WHOLE_AOT=1)
                if (SM3DL_WHOLE_AOT_LEAN_STATS)
                    target_compile_definitions(sm3dl_native_whole_aot_obj_helpers PRIVATE
                        SM3DL_WHOLE_AOT_LEAN_STATS=1)
                endif()
                if (NOT SM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS)
                    target_compile_definitions(sm3dl_native_whole_aot_obj_helpers PRIVATE
                        SM3DL_WHOLE_AOT_NO_BLOCK_ENTRY_HOOKS=1)
                endif()
            elseif (NOT _sm3dl_whole_aot_asm_shards)
                set(_sm3dl_whole_aot_obj_helpers_cpp
                    tools/sm3dl/native_game_runtime/sm3dl_whole_aot_asm_helpers.cpp)
            endif()
        endif()
        set(_sm3dl_archive_obj_shards ${_sm3dl_whole_aot_obj_shards})
        if (_sm3dl_direct_link_obj_shards)
            set(_sm3dl_archive_obj_shards)
        endif()
        # Hand-written native guest overrides (sm3dl_native_guest_overrides.cpp)
        # live in the same archive as the generated shards that call them.
        add_library(sm3dl_native_whole_aot STATIC EXCLUDE_FROM_ALL
            ${_sm3dl_whole_aot_generated_header}
            ${_sm3dl_whole_aot_hot_shards}
            ${_sm3dl_whole_aot_generated_source}
            tools/sm3dl/native_game_runtime/sm3dl_native_guest_overrides.cpp
            ${_sm3dl_whole_aot_obj_helpers_cpp}
            ${_sm3dl_whole_aot_asm_objects}
            ${_sm3dl_archive_obj_shards})
        if (_sm3dl_direct_link_obj_shards)
            target_link_libraries(sm3dl_native_whole_aot INTERFACE
                ${_sm3dl_whole_aot_obj_shards}
                sm3dl_native_whole_aot_obj_helpers)
        endif()
        if (TARGET sm3dl_native_whole_aot_cold_lib)
            target_link_libraries(sm3dl_native_whole_aot INTERFACE sm3dl_native_whole_aot_cold_lib)
        endif()
        target_include_directories(sm3dl_native_whole_aot PRIVATE
            ${SM3DL_WHOLE_AOT_GENERATED_DIR}
            tools/sm3dl/native_game_runtime
            ${SM3DL_PINNED_A32_ROOT}
            tools/sm3dl/native_a32_runtime)
        if (SM3DL_WHOLE_AOT_PRODUCT_MODE)
            # Product builds consume only generated native functions plus the
            # architectural data/VFP ABI.  The decoded A32 runtime is a legacy
            # development dependency and must not enter the product closure.
            target_link_libraries(sm3dl_native_whole_aot PUBLIC
                sm3dl_whole_aot_architecture_support
                nlohmann_json::nlohmann_json)
        else()
            target_link_libraries(sm3dl_native_whole_aot PUBLIC
                sm3dl_native_a32_runtime
                nlohmann_json::nlohmann_json)
        endif()
        target_compile_options(sm3dl_native_whole_aot PRIVATE
            "${WARNING_OVERRIDE}")
        if (SM3DL_WHOLE_AOT_LEAN_STATS)
            target_compile_definitions(sm3dl_native_whole_aot PRIVATE
                SM3DL_WHOLE_AOT_LEAN_STATS=1)
        endif()
        if (NOT SM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS)
            target_compile_definitions(sm3dl_native_whole_aot PRIVATE
                SM3DL_WHOLE_AOT_NO_BLOCK_ENTRY_HOOKS=1)
        endif()
        if (NOT MSVC)
            # Affinity-sharded guest callees are deliberately colocated so
            # normal release builds can remove their translated call ABI.
            target_compile_options(sm3dl_native_whole_aot PRIVATE
                -finline-functions)
        endif()
        # Extra flags for the generated game code only (after the build
        # type's): the build kit's trade between build time and game speed
        # (e.g. "-O1"; measured on the laptop, 2026-12-06).
        set(SM3DL_WHOLE_AOT_EXTRA_FLAGS "" CACHE STRING
            "Extra compile flags for the generated game code (semicolon list)")
        if (SM3DL_WHOLE_AOT_EXTRA_FLAGS)
            target_compile_options(sm3dl_native_whole_aot PRIVATE ${SM3DL_WHOLE_AOT_EXTRA_FLAGS})
        endif()
        if (SM3DL_WHOLE_AOT_GCSE_MEMORY_KB AND
            CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            # Functions whose RTL PRE/cprop/gcse-after-reload would exceed this
            # budget (blocks x pseudos) skip those passes; the hot ones are
            # small and come out byte for byte identical (measured with 32768).
            target_compile_options(sm3dl_native_whole_aot PRIVATE
                "--param=max-gcse-memory=${SM3DL_WHOLE_AOT_GCSE_MEMORY_KB}")
        endif()
        if (CMAKE_SYSTEM_NAME STREQUAL "NintendoSwitch")
            # The Switch release flags carry -ffast-math, which breaks the
            # exact VFP emulation of the generated code (cumulative IXC flags
            # diverge from the reference tests). Gameplay code stays exact.
            target_compile_options(sm3dl_native_whole_aot PRIVATE
                -fno-fast-math -ffp-contract=off)
        endif()
        set(_sm3dl_whole_aot_internal_header
            "${SM3DL_WHOLE_AOT_GENERATED_DIR}/sm3dl_whole_aot_generated_internal.h")
        if (SM3DL_WHOLE_AOT_PCH AND _sm3dl_whole_aot_hot_shards AND
            EXISTS "${_sm3dl_whole_aot_internal_header}")
            target_precompile_headers(sm3dl_native_whole_aot PRIVATE
                "${_sm3dl_whole_aot_internal_header}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/native_game_runtime/sm3dl_native_a32_memory.h"
                <atomic>)
            set_source_files_properties(
                tools/sm3dl/native_game_runtime/sm3dl_native_guest_overrides.cpp
                ${_sm3dl_whole_aot_obj_helpers_cpp}
                PROPERTIES SKIP_PRECOMPILE_HEADERS TRUE)
        endif()
        set(_sm3dl_whole_aot_gcc_profile OFF)
        if (SM3DL_WHOLE_AOT_THINLTO OR
            NOT SM3DL_WHOLE_AOT_PROFILE_MODE STREQUAL "none")
            if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
                NOT SM3DL_WHOLE_AOT_THINLTO AND
                SM3DL_WHOLE_AOT_PROFILE_MODE MATCHES "^(generate|use)$")
                set(_sm3dl_whole_aot_gcc_profile ON)
            elseif (NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                message(FATAL_ERROR
                    "Whole-AOT ThinLTO/profile modes require clang-cl/LLVM; "
                    "GCC supports SM3DL_WHOLE_AOT_PROFILE_MODE generate/use only")
            endif()
        endif()
        if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            execute_process(
                COMMAND "${CMAKE_CXX_COMPILER}" /clang:--print-resource-dir
                OUTPUT_VARIABLE _sm3dl_clang_resource_dir
                OUTPUT_STRIP_TRAILING_WHITESPACE
                COMMAND_ERROR_IS_FATAL ANY)
            set(_sm3dl_clang_builtins
                "${_sm3dl_clang_resource_dir}/lib/windows/clang_rt.builtins-x86_64.lib")
            if (NOT EXISTS "${_sm3dl_clang_builtins}")
                message(FATAL_ERROR
                    "LLVM builtins library does not exist: ${_sm3dl_clang_builtins}")
            endif()
            target_link_libraries(sm3dl_native_whole_aot INTERFACE
                "${_sm3dl_clang_builtins}")
        endif()
        if (SM3DL_WHOLE_AOT_THINLTO)
            target_compile_options(sm3dl_native_whole_aot PRIVATE
                -flto=thin)
        endif()
        if (_sm3dl_whole_aot_gcc_profile)
            # GCC instrumentation (gcov) of the generated shards only. Both
            # builds name each .gcda by its object path relative to their own
            # build tree (-fprofile-prefix-path), so the instrumented and the
            # optimized build may live in different build directories, but
            # they must compile the same generated C++ from the same
            # SM3DL_WHOLE_AOT_GENERATED_DIR path. Names are flat, e.g.
            # CMakeFiles#sm3dl_native_whole_aot.dir#home#...#sm3dl_whole_aot_shard_000.gcda
            if (SM3DL_WHOLE_AOT_PROFILE_MODE STREQUAL "generate")
                target_compile_options(sm3dl_native_whole_aot PRIVATE
                    "-fprofile-generate=${SM3DL_WHOLE_AOT_GCC_PROFILE_RUNTIME_DIR}"
                    "-fprofile-prefix-path=${CMAKE_BINARY_DIR}"
                    -fprofile-update=single)
                # Links libgcov into the final executable.
                target_link_options(sm3dl_native_whole_aot INTERFACE
                    -fprofile-generate)
                # Lets the program create the directory and flush counters
                # before it is closed (sm3dl_whole_aot_gcov.h).
                set(SM3DL_WHOLE_AOT_GCOV_GENERATE ON)
                target_compile_definitions(sm3dl_native_whole_aot INTERFACE
                    SM3DL_WHOLE_AOT_GCOV_GENERATE=1
                    "SM3DL_WHOLE_AOT_GCOV_DIR=\"${SM3DL_WHOLE_AOT_GCC_PROFILE_RUNTIME_DIR}\"")
            else()
                if (NOT IS_DIRECTORY "${SM3DL_WHOLE_AOT_PROFILE_FILE}")
                    message(FATAL_ERROR
                        "With GCC, SM3DL_WHOLE_AOT_PROFILE_FILE must be the "
                        "directory holding the collected .gcda files")
                endif()
                # Functions the training never reached keep their normal
                # optimization instead of being optimized for size; shards
                # without a .gcda are compiled as without a profile.
                target_compile_options(sm3dl_native_whole_aot PRIVATE
                    "-fprofile-use=${SM3DL_WHOLE_AOT_PROFILE_FILE}"
                    "-fprofile-prefix-path=${CMAKE_BINARY_DIR}"
                    -fprofile-partial-training
                    -Wno-missing-profile
                    # A function whose CFG changed since the collection run
                    # (edited runtime header) just loses its profile.
                    -Wno-error=coverage-mismatch)
                # ccache refuses -fprofile-partial-training; the launcher
                # hides it from ccache and hashes each shard's .gcda.
                if (CMAKE_CXX_COMPILER_LAUNCHER MATCHES "ccache")
                    set_property(TARGET sm3dl_native_whole_aot PROPERTY
                        CXX_COMPILER_LAUNCHER
                        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/switch/ccache-pgo.sh"
                        "${SM3DL_WHOLE_AOT_PROFILE_FILE}")
                endif()
            endif()
        elseif (SM3DL_WHOLE_AOT_PROFILE_MODE STREQUAL "generate")
            target_compile_options(sm3dl_native_whole_aot PRIVATE
                -fprofile-instr-generate)
            set(_sm3dl_clang_profile_runtime
                "${_sm3dl_clang_resource_dir}/lib/windows/clang_rt.profile-x86_64.lib")
            if (NOT EXISTS "${_sm3dl_clang_profile_runtime}")
                message(FATAL_ERROR
                    "LLVM profile runtime does not exist: "
                    "${_sm3dl_clang_profile_runtime}")
            endif()
            target_link_libraries(sm3dl_native_whole_aot INTERFACE
                "${_sm3dl_clang_profile_runtime}")
        elseif (SM3DL_WHOLE_AOT_PROFILE_MODE STREQUAL "use" OR
                SM3DL_WHOLE_AOT_PROFILE_MODE STREQUAL "sample-use")
            if (NOT EXISTS "${SM3DL_WHOLE_AOT_PROFILE_FILE}")
                message(FATAL_ERROR
                    "SM3DL_WHOLE_AOT_PROFILE_FILE does not exist")
            endif()
            if (SM3DL_WHOLE_AOT_PROFILE_MODE STREQUAL "use")
                set(_sm3dl_whole_aot_profile_option
                    "-fprofile-instr-use=${SM3DL_WHOLE_AOT_PROFILE_FILE}")
            else()
                set(_sm3dl_whole_aot_profile_option
                    "-fprofile-sample-use=${SM3DL_WHOLE_AOT_PROFILE_FILE}")
            endif()
            target_compile_options(sm3dl_native_whole_aot PRIVATE
                "${_sm3dl_whole_aot_profile_option}")
        elseif (NOT SM3DL_WHOLE_AOT_PROFILE_MODE STREQUAL "none")
            message(FATAL_ERROR
                "Invalid SM3DL_WHOLE_AOT_PROFILE_MODE: "
                "${SM3DL_WHOLE_AOT_PROFILE_MODE}")
        endif()
        if (SM3DL_WHOLE_AOT_ORDER_FILE)
            if (NOT EXISTS "${SM3DL_WHOLE_AOT_ORDER_FILE}")
                message(FATAL_ERROR
                    "SM3DL_WHOLE_AOT_ORDER_FILE does not exist")
            endif()
            target_link_options(sm3dl_native_whole_aot INTERFACE
                "/ORDER:@${SM3DL_WHOLE_AOT_ORDER_FILE}")
        endif()
        set_property(GLOBAL APPEND PROPERTY JOB_POOLS
            sm3dl_whole_aot_compile=${SM3DL_WHOLE_AOT_MAX_PARALLEL_COMPILES})
        set_property(TARGET sm3dl_native_whole_aot PROPERTY
            JOB_POOL_COMPILE sm3dl_whole_aot_compile)
        if (TARGET sm3dl_native_whole_aot_cold)
            set_property(TARGET sm3dl_native_whole_aot_cold PROPERTY
                JOB_POOL_COMPILE sm3dl_whole_aot_compile)
        endif()
        if (TARGET sm3dl_native_whole_aot_asm)
            set_property(TARGET sm3dl_native_whole_aot_asm PROPERTY
                JOB_POOL_COMPILE sm3dl_whole_aot_compile)
        endif()
        if (MSVC)
            # Generated shards do not share a compiler PDB. /Zi plus /FS
            # serialized otherwise independent translation units.
            target_compile_options(sm3dl_native_whole_aot PRIVATE /Z7)
            set_property(TARGET sm3dl_native_whole_aot PROPERTY
                MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
        endif()
        if (SM3DL_REGENERATE_WHOLE_AOT)
            option(SM3DL_WHOLE_AOT_RUST_CPP
                "Use Rust sm3dl-aot-gen --emit-cpp for whole-AOT C++ shard regeneration" ON)
            set(SM3DL_AOT_GEN_BIN "" CACHE FILEPATH
                "Optional explicit path to sm3dl-aot-gen binary")
            set(_sm3dl_rust_aot_cpp_exe "")
            if (SM3DL_WHOLE_AOT_RUST_CPP AND NOT SM3DL_WHOLE_AOT_HOT_FUNCTIONS)
                set(_sm3dl_aot_gen_candidates)
                if (SM3DL_AOT_GEN_BIN)
                    list(APPEND _sm3dl_aot_gen_candidates "${SM3DL_AOT_GEN_BIN}")
                endif()
                if (DEFINED STARBOARD_RECOMP_DIR AND STARBOARD_RECOMP_DIR)
                    list(APPEND _sm3dl_aot_gen_candidates
                        "${STARBOARD_RECOMP_DIR}/target/release/sm3dl-aot-gen"
                        "${STARBOARD_RECOMP_DIR}/target/x86_64-unknown-linux-musl/release/sm3dl-aot-gen"
                        "${STARBOARD_RECOMP_DIR}/target/aarch64-unknown-linux-musl/release/sm3dl-aot-gen"
                    )
                endif()
                list(APPEND _sm3dl_aot_gen_candidates
                    "/opt/sm3dl-aot/sm3dl-aot-gen"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/native_a32_runtime/rust_aot/target/release/sm3dl-aot-gen"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/native_a32_runtime/rust_aot/target/x86_64-unknown-linux-musl/release/sm3dl-aot-gen"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/native_a32_runtime/rust_aot/target/aarch64-unknown-linux-musl/release/sm3dl-aot-gen"
                )
                foreach(_sm3dl_ag_cand IN LISTS _sm3dl_aot_gen_candidates)
                    if (_sm3dl_ag_cand AND EXISTS "${_sm3dl_ag_cand}")
                        execute_process(
                            COMMAND "${_sm3dl_ag_cand}" --help
                            RESULT_VARIABLE _sm3dl_ag_rc
                            OUTPUT_QUIET ERROR_QUIET)
                        if (_sm3dl_ag_rc EQUAL 0)
                            set(_sm3dl_rust_aot_cpp_exe "${_sm3dl_ag_cand}")
                            break()
                        endif()
                    endif()
                endforeach()
            endif()
            set(_sm3dl_whole_aot_code_arguments)
            set(_sm3dl_whole_aot_code_dependencies)
            if (SM3DL_WHOLE_AOT_CODE_BIN)
                list(APPEND _sm3dl_whole_aot_code_arguments
                    --code "${SM3DL_WHOLE_AOT_CODE_BIN}")
                list(APPEND _sm3dl_whole_aot_code_dependencies
                    "${SM3DL_WHOLE_AOT_CODE_BIN}")
            endif()
            set(_sm3dl_whole_aot_hot_arguments)
            if (SM3DL_WHOLE_AOT_HOT_FUNCTIONS)
                set(_sm3dl_whole_aot_hot_arguments
                    --hot-functions "${SM3DL_WHOLE_AOT_HOT_FUNCTIONS}")
                list(APPEND _sm3dl_whole_aot_code_dependencies
                    "${SM3DL_WHOLE_AOT_HOT_FUNCTIONS}")
            endif()
            set(_sm3dl_whole_aot_generation_stamp
                "${SM3DL_WHOLE_AOT_GENERATED_DIR}/generation.stamp")
            if (_sm3dl_rust_aot_cpp_exe)
                message(STATUS "Whole-AOT C++ shard regeneration: Rust (${_sm3dl_rust_aot_cpp_exe} --emit-cpp; pass -DSM3DL_WHOLE_AOT_RUST_CPP=OFF for Python fallback)")
                add_custom_command(
                    OUTPUT "${_sm3dl_whole_aot_generation_stamp}"
                    COMMAND "${_sm3dl_rust_aot_cpp_exe}"
                        --emit-cpp
                        --program "${SM3DL_WHOLE_AOT_PROGRAM}"
                        --selection "${SM3DL_WHOLE_AOT_SELECTION}"
                        ${_sm3dl_whole_aot_code_arguments}
                        --out-dir "${SM3DL_WHOLE_AOT_GENERATED_DIR}"
                        --shards "${SM3DL_WHOLE_AOT_SHARD_COUNT}"
                        --giant-function-instructions "${SM3DL_WHOLE_AOT_GIANT_FUNCTION_INSTRUCTIONS}"
                        $<$<BOOL:${SM3DL_WHOLE_AOT_NATIVE_VFP_AARCH64}>:--native-vfp-aarch64>
                        $<$<NOT:$<BOOL:${SM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS}>>:--no-block-entry-hooks>
                    COMMAND ${CMAKE_COMMAND} -E touch
                        "${_sm3dl_whole_aot_generation_stamp}"
                    DEPENDS
                        "${_sm3dl_rust_aot_cpp_exe}"
                        "${SM3DL_WHOLE_AOT_SELECTION}"
                        "${SM3DL_WHOLE_AOT_PROGRAM}"
                        ${_sm3dl_whole_aot_code_dependencies}
                    COMMENT "Regenerating whole-AOT C++ shards with Rust sm3dl-aot-gen --emit-cpp"
                    VERBATIM)
            else()
                message(STATUS "Whole-AOT C++ shard regeneration: Python fallback (SM3DL_WHOLE_AOT_RUST_CPP=${SM3DL_WHOLE_AOT_RUST_CPP})")
                find_package(Python3 REQUIRED COMPONENTS Interpreter)
                add_custom_command(
                    OUTPUT "${_sm3dl_whole_aot_generation_stamp}"
                    COMMAND ${Python3_EXECUTABLE}
                        "${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/native_a32_runtime/generate_whole_aot_cpp.py"
                        --program "${SM3DL_WHOLE_AOT_PROGRAM}"
                        --selection "${SM3DL_WHOLE_AOT_SELECTION}"
                        ${_sm3dl_whole_aot_code_arguments}
                        --output "${SM3DL_WHOLE_AOT_GENERATED_DIR}"
                        --shards "${SM3DL_WHOLE_AOT_SHARD_COUNT}"
                        --shard-strategy "${SM3DL_WHOLE_AOT_SHARD_STRATEGY}"
                        --giant-function-instructions "${SM3DL_WHOLE_AOT_GIANT_FUNCTION_INSTRUCTIONS}"
                        ${_sm3dl_whole_aot_hot_arguments}
                        $<$<BOOL:${SM3DL_WHOLE_AOT_NATIVE_VFP_AARCH64}>:--native-vfp-aarch64>
                    COMMAND ${CMAKE_COMMAND} -E touch
                        "${_sm3dl_whole_aot_generation_stamp}"
                    DEPENDS
                        "${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/native_a32_runtime/generate_whole_aot_cpp.py"
                        "${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/native_a32_runtime/generate_whole_aot.py"
                        "${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/native_a32_runtime/generate_aot.py"
                        "${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/native_a32_runtime/whole_aot_cpp.py"
                        "${SM3DL_WHOLE_AOT_SELECTION}"
                        "${SM3DL_WHOLE_AOT_PROGRAM}"
                        ${_sm3dl_whole_aot_code_dependencies}
                    COMMENT "Regenerating ${SM3DL_WHOLE_AOT_SHARD_STRATEGY} whole-AOT C++ shards"
                    VERBATIM)
            endif()
            add_custom_target(sm3dl_generate_whole_aot_cpp
                DEPENDS "${_sm3dl_whole_aot_generation_stamp}")
            add_dependencies(sm3dl_native_whole_aot
                sm3dl_generate_whole_aot_cpp)
        endif()
        set_property(TARGET sm3dl_native_whole_aot PROPERTY FOLDER Tools)
    elseif (EXISTS "${SM3DL_WHOLE_AOT_PREBUILT_LIBRARY}")
        add_library(sm3dl_native_whole_aot STATIC IMPORTED GLOBAL)
        set_target_properties(sm3dl_native_whole_aot PROPERTIES
            IMPORTED_LOCATION "${SM3DL_WHOLE_AOT_PREBUILT_LIBRARY}")
        if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            execute_process(
                COMMAND "${CMAKE_CXX_COMPILER}" /clang:--print-resource-dir
                OUTPUT_VARIABLE _sm3dl_clang_resource_dir
                OUTPUT_STRIP_TRAILING_WHITESPACE
                COMMAND_ERROR_IS_FATAL ANY)
            set(_sm3dl_clang_builtins
                "${_sm3dl_clang_resource_dir}/lib/windows/clang_rt.builtins-x86_64.lib")
            if (NOT EXISTS "${_sm3dl_clang_builtins}")
                message(FATAL_ERROR
                    "LLVM builtins library does not exist: ${_sm3dl_clang_builtins}")
            endif()
            target_link_libraries(sm3dl_native_whole_aot INTERFACE
                "${_sm3dl_clang_builtins}")
        endif()
        # Compile the small registry in the consumer so runtime dispatch
        # contracts can evolve without rebuilding every prebuilt AOT shard.
        # The archive registry member is then left unselected by the linker.
        target_sources(sm3dl_native_a32_process PRIVATE
            "${_sm3dl_whole_aot_generated_source}")
    endif()
    if (TARGET sm3dl_native_whole_aot)
        if (SM3DL_WHOLE_AOT_PRODUCT_MODE)
            add_custom_target(sm3dl_audit_whole_aot_product
                COMMAND ${Python3_EXECUTABLE}
                    "${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/native_a32_runtime/audit_whole_aot_product.py"
                    --manifest "${SM3DL_WHOLE_AOT_PRODUCT_MANIFEST}"
                    --program "${SM3DL_WHOLE_AOT_PROGRAM}"
                    --selection "${SM3DL_WHOLE_AOT_SELECTION}"
                    --code "${SM3DL_WHOLE_AOT_CODE_BIN}"
                    --exheader "${SM3DL_WHOLE_AOT_EXHEADER}"
                    --generated-manifest
                    "${_sm3dl_whole_aot_generated_manifest}"
                DEPENDS
                    "${SM3DL_WHOLE_AOT_PROGRAM}"
                    "${SM3DL_WHOLE_AOT_SELECTION}"
                    "${SM3DL_WHOLE_AOT_CODE_BIN}"
                    "${SM3DL_WHOLE_AOT_EXHEADER}"
                    "${SM3DL_WHOLE_AOT_PRODUCT_MANIFEST}"
                    "${_sm3dl_whole_aot_generated_manifest}"
                COMMENT "Auditing zero-residual whole-AOT product closure"
                VERBATIM)
            if (TARGET sm3dl_generate_whole_aot_cpp)
                add_dependencies(sm3dl_audit_whole_aot_product
                    sm3dl_generate_whole_aot_cpp)
            endif()
            add_dependencies(sm3dl_native_a32_process
                sm3dl_audit_whole_aot_product)
            target_compile_definitions(sm3dl_native_a32_process_core PRIVATE
                SM3DL_WHOLE_AOT_PRODUCT_MODE=1)
            target_compile_definitions(sm3dl_native_a32_process PRIVATE
                SM3DL_WHOLE_AOT_PRODUCT_MODE=1)
        endif()
        if (SM3DL_WHOLE_AOT_THINLTO_CACHE_DIR)
            file(MAKE_DIRECTORY "${SM3DL_WHOLE_AOT_THINLTO_CACHE_DIR}")
            target_link_options(sm3dl_native_whole_aot INTERFACE
                "/lldltocache:${SM3DL_WHOLE_AOT_THINLTO_CACHE_DIR}")
        endif()
        target_link_libraries(sm3dl_native_a32_process PUBLIC
            sm3dl_native_whole_aot)
        target_include_directories(sm3dl_native_a32_process PRIVATE
            ${SM3DL_WHOLE_AOT_GENERATED_DIR})
        target_compile_definitions(sm3dl_native_a32_process PRIVATE
            SM3DL_NATIVE_GENERATED_WHOLE_AOT=1)
        if (SM3DL_REBUILD_WHOLE_AOT)
            target_compile_definitions(sm3dl_native_whole_aot PRIVATE
                SM3DL_NATIVE_GENERATED_WHOLE_AOT=1)
            target_compile_definitions(sm3dl_native_a32_process PRIVATE
                SM3DL_GUEST_OVERRIDES=1)
        endif()
    endif()
endif()
if (SM3DL_REQUIRE_WHOLE_AOT AND NOT TARGET sm3dl_native_whole_aot AND
    NOT SM3DL_DIRECT_AOT_PLUGIN)
    message(FATAL_ERROR
        "SM3DL_REQUIRE_WHOLE_AOT is ON, but no whole-AOT backend was "
        "configured. Generated metadata must exist in "
        "${SM3DL_WHOLE_AOT_GENERATED_DIR} and either "
        "SM3DL_REBUILD_WHOLE_AOT must be ON or "
        "SM3DL_WHOLE_AOT_PREBUILT_LIBRARY must name an existing archive "
        "(configured value: ${SM3DL_WHOLE_AOT_PREBUILT_LIBRARY}).")
endif()
if (EXISTS "${SM3DL_MASS_AOT_GENERATED_DIR}/sm3dl_mass_generated.h" AND
    EXISTS "${SM3DL_MASS_AOT_GENERATED_DIR}/sm3dl_mass_function_boundaries.h" AND
    EXISTS "${SM3DL_MASS_AOT_PREBUILT_LIBRARY}")
    add_library(sm3dl_native_mass_aot STATIC IMPORTED GLOBAL)
    set_target_properties(sm3dl_native_mass_aot PROPERTIES
        IMPORTED_LOCATION "${SM3DL_MASS_AOT_PREBUILT_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${SM3DL_MASS_AOT_GENERATED_DIR}")
    target_link_libraries(sm3dl_native_a32_process PUBLIC
        sm3dl_native_mass_aot)
    foreach(_sm3dl_proc_tgt IN ITEMS sm3dl_native_a32_process_core sm3dl_native_a32_process)
        target_include_directories(${_sm3dl_proc_tgt} PRIVATE
            ${SM3DL_MASS_AOT_GENERATED_DIR}
            tools/sm3dl/native_a32_runtime/mass_cpp)
        target_compile_definitions(${_sm3dl_proc_tgt} PRIVATE
            SM3DL_NATIVE_GENERATED_MASS_AOT=1)
    endforeach()
    unset(_sm3dl_proc_tgt)
    if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        execute_process(
            COMMAND "${CMAKE_CXX_COMPILER}" /clang:--print-resource-dir
            OUTPUT_VARIABLE _sm3dl_mass_clang_resource_dir
            OUTPUT_STRIP_TRAILING_WHITESPACE
            COMMAND_ERROR_IS_FATAL ANY)
        set(_sm3dl_mass_clang_builtins
            "${_sm3dl_mass_clang_resource_dir}/lib/windows/clang_rt.builtins-x86_64.lib")
        if (NOT EXISTS "${_sm3dl_mass_clang_builtins}")
            message(FATAL_ERROR
                "LLVM builtins library does not exist: ${_sm3dl_mass_clang_builtins}")
        endif()
        target_link_libraries(sm3dl_native_mass_aot INTERFACE
            "${_sm3dl_mass_clang_builtins}")
    endif()
endif()

target_compile_options(sm3dl_native_a32_process PRIVATE "${WARNING_OVERRIDE}")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    target_compile_options(sm3dl_native_a32_process PRIVATE
        $<$<CONFIG:RelWithDebInfo>:/Ob2>)
    target_compile_definitions(sm3dl_native_a32_process PRIVATE NOMINMAX)
    set_property(TARGET sm3dl_native_a32_process PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_property(TARGET sm3dl_native_a32_process PROPERTY FOLDER Tools)

# The mass-AOT tests compile against the generated A32 AOT header, so they exist
# only in a tree configured with those generated inputs.
if (TARGET sm3dl_native_a32_aot)
    add_executable(sm3dl_native_mass_aot_tests EXCLUDE_FROM_ALL
        tools/sm3dl/native_game_runtime/sm3dl_native_mass_aot_tests.cpp)
    target_link_libraries(sm3dl_native_mass_aot_tests PRIVATE
        sm3dl_native_a32_process
        sm3dl_native_a32_aot)
    target_include_directories(sm3dl_native_mass_aot_tests PRIVATE
        ${SM3DL_A32_AOT_GENERATED_DIR})
    if (TARGET sm3dl_native_mass_aot)
        target_include_directories(sm3dl_native_mass_aot_tests PRIVATE
            ${SM3DL_MASS_AOT_GENERATED_DIR}
            tools/sm3dl/native_a32_runtime/mass_cpp)
    endif()
    target_compile_options(sm3dl_native_mass_aot_tests PRIVATE
        "${WARNING_OVERRIDE}")
    sm3dl_target_defaults(sm3dl_native_mass_aot_tests NO_WARNING_OVERRIDE FOLDER Tests)
endif()
