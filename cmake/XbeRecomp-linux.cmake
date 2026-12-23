# Original Xbox static recompilation on Linux: the host runtime and the game's recompiled code linked into one
# executable (no DLL, no first-start build yet). Used instead of XbeRecomp.cmake when CMAKE_SYSTEM_NAME is Linux; the
# Windows file is not read. The recompiler itself does not run here yet: the generated sources come from a Windows
# build (XBE_GEN_DIR).
include_guard(GLOBAL)

get_filename_component(XBE_SDK_DIR ${CMAKE_CURRENT_LIST_DIR}/.. ABSOLUTE)

# where the recompiler's output is: x86_recomp.N.cpp, x86_func_mapping.cpp, x86_recomp_shared.h, image_symbols.h
set(XBE_GEN_DIR "" CACHE PATH "folder with the generated x86_recomp.*.cpp of the image")
# the optimisation of the generated code (-O1 builds much faster, -O2 is what Windows uses)
set(XBE_GEN_OPT "-O2" CACHE STRING "optimisation flag for the generated code")
# the xbe the generated code was made from: its SHA-1 goes into the executable (the file is only read for the hash)
set(XBE_FILE "" CACHE FILEPATH "the game's default.xbe (read for its SHA-1)")
set(XBE_SHA1 "" CACHE STRING "SHA-1 of that xbe when the file is not at hand")

# Windows only parts of the runtime: the window, renderers, XAudio2, SDL input, the Windows app shell
set(XBE_LINUX_EXCLUDE
    "/app/(main|panel|focus_pause|game_code|handover|settings|splash|system_info)\\.cpp$"
    "/core/input\\.cpp$"
    "/audio/xaudio2\\.cpp$"
    "/gpu/(backend_common|d3d11|d3d12|leiasr|movies|shader_builds|spirv|texturedumper|vulkan|vulkan_api|xr)\\.cpp$")

# add_xbe_image_linux(<target> <xbe name> <host sources...>): the runtime, the image's generated code and the host
# sources the game gives (its hooks and its GameInfo)
function(add_xbe_image_linux target xbe)
    set(host_sources ${ARGN})
    if(NOT XBE_GEN_DIR OR NOT EXISTS ${XBE_GEN_DIR}/x86_func_mapping.cpp)
        message(FATAL_ERROR "set XBE_GEN_DIR to the folder with the generated code (x86_func_mapping.cpp)")
    endif()
    file(GLOB GEN_SOURCES CONFIGURE_DEPENDS ${XBE_GEN_DIR}/x86_recomp.*.cpp ${XBE_GEN_DIR}/x86_func_mapping.cpp)
    file(GLOB RUNTIME_SOURCES CONFIGURE_DEPENDS ${XBE_SDK_DIR}/runtime/*/*.cpp)
    foreach(pattern ${XBE_LINUX_EXCLUDE})
        list(FILTER RUNTIME_SOURCES EXCLUDE REGEX "${pattern}")
    endforeach()
    # the xbe's SHA-1: the executable checks the game it finds is the release it was made from
    if(XBE_FILE)
        file(SHA1 ${XBE_FILE} XBE_SHA1)
    endif()
    if(NOT XBE_SHA1)
        message(FATAL_ERROR "set XBE_FILE (default.xbe) or XBE_SHA1")
    endif()
    set(XBE_HASH ${CMAKE_CURRENT_BINARY_DIR}/${target}_xbe.cpp)
    file(CONFIGURE OUTPUT ${XBE_HASH} CONTENT "extern const char kImageSha1[] = \"${XBE_SHA1}\";\n")

    # the generated code: huge functions, no warnings wanted, the hooks' strong symbols replace its weak aliases
    add_library(${target}_gen OBJECT ${GEN_SOURCES})
    set_target_properties(${target}_gen PROPERTIES CXX_EXTENSIONS OFF)
    target_include_directories(${target}_gen PRIVATE ${XBE_SDK_DIR}/runtime ${XBE_GEN_DIR})
    # flag parity with the Windows code DLL (cmake/XbeRecomp.cmake): the same freestanding headers (builtin math, no C
    # library headers) and -nostdinc/-nostdinc++, so both builds see the same std:: functions in the generated code. The
    # DLL's -fms-compatibility-version and -O2 are Windows/ABI specific; -O comes from XBE_GEN_OPT here.
    target_include_directories(${target}_gen SYSTEM PRIVATE ${XBE_SDK_DIR}/runtime/cpu/freestanding)
    target_compile_options(${target}_gen PRIVATE ${XBE_GEN_OPT} -fno-strict-aliasing -ffp-contract=off -nostdinc -nostdinc++ -w)
    target_compile_definitions(${target}_gen PRIVATE NDEBUG X86_GAME_CODE)

    add_executable(${target} ${RUNTIME_SOURCES} ${host_sources} ${XBE_HASH} $<TARGET_OBJECTS:${target}_gen>)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${XBE_SDK_DIR}/runtime
        ${XBE_SDK_DIR}/runtime/compat ${XBE_GEN_DIR})
    target_compile_options(${target} PRIVATE -fno-strict-aliasing -include ${XBE_SDK_DIR}/runtime/compat/linux_prelude.h)
    target_link_libraries(${target} PRIVATE pthread dl)
endfunction()
