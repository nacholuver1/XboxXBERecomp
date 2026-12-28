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

# SDL3 (static, the window and later the input) and the Vulkan headers (the loader is opened at run time), the versions
# cmake/XbeRecomp.cmake pins
include(FetchContent)
set(SDL_SHARED OFF CACHE BOOL "" FORCE)
set(SDL_STATIC ON CACHE BOOL "" FORCE)
set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
set(SDL_TESTS OFF CACHE BOOL "" FORCE)
set(SDL_INSTALL OFF CACHE BOOL "" FORCE)
set(SDL_RENDER OFF CACHE BOOL "" FORCE)
set(SDL_GPU OFF CACHE BOOL "" FORCE)
set(SDL_CAMERA OFF CACHE BOOL "" FORCE)
set(SDL_ASSERTIONS release CACHE STRING "" FORCE)
FetchContent_Declare(SDL3 GIT_REPOSITORY https://github.com/libsdl-org/SDL.git GIT_TAG release-3.4.16 GIT_SHALLOW TRUE)
FetchContent_Declare(vulkan_headers GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git GIT_TAG v1.4.304
    GIT_SHALLOW TRUE)
# toml++, the version cmake/XbeRecomp.cmake pins: the runtime reads settings.toml with it, and the recompiler its configs
FetchContent_Declare(tomlplusplus GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git GIT_TAG v3.4.0 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(SDL3 vulkan_headers tomlplusplus)

# The recompiler (tools/recomp), the same sources the Windows build compiles: opt in with -DXBE_BUILD_RECOMP=ON. Zydis and
# toml++ are the versions cmake/XbeRecomp.cmake pins; -DFETCHCONTENT_SOURCE_DIR_ZYDIS=<dir> and
# -DFETCHCONTENT_SOURCE_DIR_TOMLPLUSPLUS=<dir> use an existing copy instead of fetching them.
option(XBE_BUILD_RECOMP "build xbe_recomp, the x86 to C++ recompiler" OFF)
if(XBE_BUILD_RECOMP)
    set(ZYDIS_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(ZYDIS_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(ZYDIS_BUILD_DOXYGEN OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(zydis GIT_REPOSITORY https://github.com/zyantific/zydis.git GIT_TAG v4.1.1 GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(zydis)
    file(GLOB XBE_RECOMP_SOURCES CONFIGURE_DEPENDS ${XBE_SDK_DIR}/tools/recomp/*.cpp)
    add_executable(xbe_recomp ${XBE_RECOMP_SOURCES})
    target_include_directories(xbe_recomp PRIVATE ${XBE_SDK_DIR}/runtime ${XBE_SDK_DIR}/tools/recomp)
    target_link_libraries(xbe_recomp PRIVATE Zydis tomlplusplus::tomlplusplus)
endif()

# DXC's Linux build, the shader compiler of the Vulkan renderer (runtime/linux/dxc_bridge.cpp opens libdxcompiler.so at
# run time). The pin, the same release as the Windows zip cmake/XbeRecomp.cmake fetches:
#   https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.8.2505.1/linux_dxc_2025_07_14.x86_64.tar.gz
#   12,648,060 bytes, SHA-256 f2213da1fc99dc8778c8823078e16ba97c7f80f86a1d4520ab1adf4b462bc48c
# Unpack it (tar xzf, after listing it: no absolute or .. paths) into XBE_DXC_ROOT. The build needs include/dxc/dxcapi.h
# from it; the run finds lib/libdxcompiler.so there (the folder is baked in) unless the environment's XBE_DXC_DIR names
# another folder holding it.
set(XBE_DXC_ROOT "$ENV{HOME}/tools/dxc-2025_07_14" CACHE PATH "the unpacked linux_dxc_2025_07_14 release (include/, lib/)")

# Android has no ready DXC build: -DXBE_GLSLANG_DIR=<glslang source> and -DXBE_SPIRV_TOOLS_DIR=<SPIRV-Tools source with
# external/spirv-headers inside> compile the shaders with glslang instead
# (runtime/linux/glslang_bridge.cpp). Pinned: glslang 16.6.0, the zip of the tag, SHA-256
#   a405dc18a69941044cf0cae820c0c2bd960f92dcb3810d0bc249447cc46f04e9
set(XBE_GLSLANG_DIR "" CACHE PATH "glslang source, to compile shaders with it instead of DXC")
set(XBE_SPIRV_TOOLS_DIR "" CACHE PATH "SPIRV-Tools source for glslang's legalisation")
if(XBE_GLSLANG_DIR)
    set(SPIRV-Headers_SOURCE_DIR ${XBE_SPIRV_TOOLS_DIR}/external/spirv-headers)
    set(SPIRV_SKIP_TESTS ON CACHE BOOL "" FORCE)
    set(SPIRV_SKIP_EXECUTABLES ON CACHE BOOL "" FORCE)
    set(SPIRV_WERROR OFF CACHE BOOL "" FORCE)
    add_subdirectory(${XBE_SPIRV_TOOLS_DIR} ${CMAKE_BINARY_DIR}/spirv-tools EXCLUDE_FROM_ALL)
    foreach(option ENABLE_GLSLANG_BINARIES GLSLANG_TESTS BUILD_EXTERNAL GLSLANG_ENABLE_INSTALL)
        set(${option} OFF CACHE BOOL "" FORCE)
    endforeach()
    set(ALLOW_EXTERNAL_SPIRV_TOOLS ON CACHE BOOL "" FORCE)
    set(ENABLE_OPT ON CACHE BOOL "" FORCE)
    add_subdirectory(${XBE_GLSLANG_DIR} ${CMAKE_BINARY_DIR}/glslang EXCLUDE_FROM_ALL)
endif()

# Windows only parts of the runtime: the window, Direct3D renderers, XAudio2, SDL input, the Windows app shell.
# gpu/spirv.cpp and gpu/texturedumper.cpp are Windows only too: runtime/linux/gpu_stubs_linux.cpp stands in for them
set(XBE_LINUX_EXCLUDE
    "/app/(main|panel|focus_pause|game_code|handover|settings|splash|system_info)\\.cpp$"
    "/linux/(dxc|glslang)_bridge\\.cpp$"
    "/linux/first_start_linux\\.cpp$"
    "/linux/disc_jni_android\\.cpp$"
    "/core/input\\.cpp$"
    "/audio/xaudio2\\.cpp$"
    "/gpu/(d3d11|d3d12|leiasr|movies|spirv|texturedumper|xr)\\.cpp$")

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
    # -DXBE_SPLIT_GAME=ON (Android app): the generated code is a library of its own, libgame.so, linked with a bare
    # linker (no system libraries), so that libmain.so can be shipped without any of it
    if(XBE_SPLIT_GAME)
        if(NOT ANDROID OR NOT XBE_ANDROID_APP)
            message(FATAL_ERROR "XBE_SPLIT_GAME needs the Android app build (-DXBE_ANDROID_APP=ON)")
        endif()
        # atomics inline: the helpers they would call live in a compiler library the bare link does not have
        target_compile_options(${target}_gen PRIVATE -mno-outline-atomics)
    endif()

    # the DXC bridge sees DXC's own Windows types (WinAdapter.h), so it is built apart from the runtime's shims
    if(XBE_GLSLANG_DIR)
        add_library(${target}_dxc OBJECT ${XBE_SDK_DIR}/runtime/linux/glslang_bridge.cpp)
        target_link_libraries(${target}_dxc PRIVATE glslang SPIRV glslang-default-resource-limits)
    elseif(NOT EXISTS ${XBE_DXC_ROOT}/include/dxc/dxcapi.h)
        message(FATAL_ERROR "DXC not found: unpack the pinned linux_dxc release into XBE_DXC_ROOT (${XBE_DXC_ROOT}); see cmake/XbeRecomp-linux.cmake")
    else()
        add_library(${target}_dxc OBJECT ${XBE_SDK_DIR}/runtime/linux/dxc_bridge.cpp)
        target_include_directories(${target}_dxc PRIVATE ${XBE_DXC_ROOT}/include)
        # a release build (XBE_DXC_NO_BAKE=ON) names no folder of the builder; the driver sets XBE_DXC_DIR instead
        if(NOT XBE_DXC_NO_BAKE)
            target_compile_definitions(${target}_dxc PRIVATE XBE_DXC_DEFAULT_DIR="${XBE_DXC_ROOT}/lib")
        endif()
    endif()

    # everything but the generated code and the xbe hash is one object library (${target}_host): the first-start recipe
    # ships its objects, the player's machine compiles only the generated parts and links them with these
    add_library(${target}_host OBJECT ${RUNTIME_SOURCES} ${host_sources})
    target_include_directories(${target}_host PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${XBE_SDK_DIR}/runtime
        ${XBE_SDK_DIR}/runtime/compat ${XBE_GEN_DIR})
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        target_include_directories(${target}_host PRIVATE ${XBE_SDK_DIR}/runtime/compat/neon)
    endif()
    # the prelude is C++: a game's C sources (a library of its own) go without it
    target_compile_options(${target}_host PRIVATE -fno-strict-aliasing
        "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include ${XBE_SDK_DIR}/runtime/compat/linux_prelude.h>")
    target_link_libraries(${target}_host PRIVATE Vulkan::Headers SDL3::SDL3-static tomlplusplus::tomlplusplus)
    # -DXBE_ANDROID_APP=ON: the same objects as libmain.so for the app (runtime/linux/main_linux.cpp)
    if(XBE_SPLIT_GAME)
        # libmain.so keeps the game's tables and original functions unresolved; libgame.so brings them, loaded first and
        # pulling libmain.so in. -z global puts libmain's hooks ahead of the generated code's weak functions.
        add_library(${target} SHARED ${XBE_HASH} $<TARGET_OBJECTS:${target}_host> $<TARGET_OBJECTS:${target}_dxc>)
        set_target_properties(${target} PROPERTIES OUTPUT_NAME main)
        target_compile_definitions(${target}_host PRIVATE XBE_SPLIT_GAME)
        target_link_options(${target} PRIVATE -Wl,-z,undefs -Wl,-z,global)
        add_library(${target}_code SHARED ${XBE_SDK_DIR}/runtime/linux/game_library.c $<TARGET_OBJECTS:${target}_gen>)
        set_target_properties(${target}_code PROPERTIES OUTPUT_NAME game LINKER_LANGUAGE CXX)
        target_link_libraries(${target}_code PRIVATE ${target})
        target_link_options(${target}_code PRIVATE -nostdlib -nostdlib++ -Wl,-z,undefs)
        # the app's first start (no generated code in either): the build step, run from the native library folder, and
        # the setup screen's disc reader
        set(known ${XBE_SHA1} ${XBE_EXTRA_SHA1})
        string(REPLACE ";" "," known "${known}")
        add_executable(csbuild ${XBE_SDK_DIR}/runtime/linux/first_start_linux.cpp ${XBE_SDK_DIR}/runtime/linux/paths_linux.cpp
            ${XBE_SDK_DIR}/runtime/kernel/disc.cpp ${XBE_SDK_DIR}/runtime/kernel/crypto.cpp)
        add_library(csdisc SHARED ${XBE_SDK_DIR}/runtime/linux/disc_jni_android.cpp ${XBE_SDK_DIR}/runtime/kernel/disc.cpp)
        foreach(t csbuild csdisc)
            target_include_directories(${t} PRIVATE ${XBE_SDK_DIR}/runtime ${XBE_SDK_DIR}/runtime/compat
                ${CMAKE_CURRENT_SOURCE_DIR}/src)
            target_compile_options(${t} PRIVATE
                "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include ${XBE_SDK_DIR}/runtime/compat/linux_prelude.h>")
        endforeach()
        target_compile_definitions(csbuild PRIVATE CS_KNOWN_XBE_SHA1="${known}" CS_GAME_EXE="libgame.so"
            CS_VERSION="${PROJECT_VERSION}")
        set_target_properties(csbuild PROPERTIES OUTPUT_NAME csbuild PREFIX lib SUFFIX .so)
    elseif(ANDROID AND XBE_ANDROID_APP)
        add_library(${target} SHARED ${XBE_HASH} $<TARGET_OBJECTS:${target}_host> $<TARGET_OBJECTS:${target}_gen>
            $<TARGET_OBJECTS:${target}_dxc>)
        set_target_properties(${target} PROPERTIES OUTPUT_NAME main)
    else()
        add_executable(${target} ${XBE_HASH} $<TARGET_OBJECTS:${target}_host> $<TARGET_OBJECTS:${target}_gen>
            $<TARGET_OBJECTS:${target}_dxc>)
    endif()
    target_link_libraries(${target} PRIVATE $<$<NOT:$<PLATFORM_ID:Android>>:pthread> dl $<$<PLATFORM_ID:Android>:log> Vulkan::Headers SDL3::SDL3-static)
    if(XBE_GLSLANG_DIR)
        target_link_libraries(${target} PRIVATE glslang SPIRV glslang-default-resource-limits)
    endif()

    # the first-start driver and its recipe, see add_xbe_first_start_linux below
    set(XBE_FIRST_START_SHA1 ${XBE_SHA1} ${XBE_EXTRA_SHA1})
    set(XBE_FIRST_START_SHA1 ${XBE_FIRST_START_SHA1} PARENT_SCOPE)
    set(XBE_FIRST_START_IMAGE ${target} PARENT_SCOPE)
endfunction()

# add_xbe_first_start_linux(<game exe name> <config.toml> [<xdk dir>]): after add_xbe_image_linux (and
# -DXBE_BUILD_RECOMP=ON), the target ${image}_dist: a folder <build>/dist with what a player's copy ships, no generated
# code in it:
#   crimsonskies            the driver (runtime/linux/first_start_linux.cpp): finds the game, recompiles and compiles
#                           it on first start, then runs <data>/gamecode/<game exe name>
#   xbe_recomp              the recompiler
#   recipe/recipe.txt       the compile and link recipe (flags, object list, hashes), written here from the targets
#   recipe/objs, libs       the object files of the runtime, the game's hooks and the DXC bridge, and libSDL3.a
#   recipe/runtime/cpu      the headers the generated code includes
#   recipe/config, xdk      the recompiler's inputs
# Variables: XBE_EXTRA_SHA1 (more xbe SHA-1s the build accepts, set before add_xbe_image_linux).
function(add_xbe_first_start_linux game_exe config)
    # the first-start recipe ships no glslang libraries: a glslang build (Android) has no first-start distribution
    if(XBE_GLSLANG_DIR)
        return()
    endif()
    set(image ${XBE_FIRST_START_IMAGE})
    if(NOT TARGET xbe_recomp)
        message(FATAL_ERROR "the first-start driver needs -DXBE_BUILD_RECOMP=ON")
    endif()
    set(xdk ${ARGV2})
    if(NOT xdk)
        set(xdk ${CMAKE_CURRENT_SOURCE_DIR}/sdk/xdk)
    endif()
    string(REPLACE ";" "," known "${XBE_FIRST_START_SHA1}")
    add_executable(${image}_start ${XBE_SDK_DIR}/runtime/linux/first_start_linux.cpp ${XBE_SDK_DIR}/runtime/linux/paths_linux.cpp
        ${XBE_SDK_DIR}/runtime/kernel/disc.cpp ${XBE_SDK_DIR}/runtime/kernel/crypto.cpp)
    target_include_directories(${image}_start PRIVATE ${XBE_SDK_DIR}/runtime ${XBE_SDK_DIR}/runtime/compat
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_options(${image}_start PRIVATE -include ${XBE_SDK_DIR}/runtime/compat/linux_prelude.h)
    target_compile_definitions(${image}_start PRIVATE CS_KNOWN_XBE_SHA1="${known}" CS_GAME_EXE="${game_exe}"
        CS_VERSION="${PROJECT_VERSION}")
    # tests only: lets the driver take the shader compiler archive from CS_DXC_URL (file://); never in a release
    if(XBE_FIRST_START_TEST_HOOKS)
        target_compile_definitions(${image}_start PRIVATE CS_TEST_HOOKS=1)
    endif()

    # the recipe's input: absolute paths and flags (generator expressions), turned into recipe.txt by linux_recipe.cmake
    set(in ${CMAKE_CURRENT_BINARY_DIR}/${image}_recipe_in.txt)
    file(GENERATE OUTPUT ${in} CONTENT
"version ${PROJECT_VERSION}
game_exe ${game_exe}
config ${config}
xdk ${xdk}
gen_dir ${XBE_GEN_DIR}
runtime_cpu ${XBE_SDK_DIR}/runtime/cpu
sdl_lib $<TARGET_FILE:SDL3::SDL3-static>
xbe_recomp $<TARGET_FILE:xbe_recomp>
driver $<TARGET_FILE:${image}_start>
opt ${XBE_GEN_OPT}
cxxflags ${CMAKE_CXX_FLAGS}
objs $<JOIN:$<TARGET_OBJECTS:${image}_host>,;>
objs $<JOIN:$<TARGET_OBJECTS:${image}_dxc>,;>
")
    add_custom_target(${image}_dist ALL
        COMMAND ${CMAKE_COMMAND} -DIN=${in} -DOUT=${CMAKE_CURRENT_BINARY_DIR}/dist
            -P ${XBE_SDK_DIR}/cmake/linux_recipe.cmake
        DEPENDS ${image}_start xbe_recomp ${image}_host ${image}_dxc
        COMMENT "first-start folder (dist)")
endfunction()
