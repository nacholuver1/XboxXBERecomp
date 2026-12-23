# Linux first start: makes <OUT> (the dist folder) from the build's outputs. Run as a build step by
# add_xbe_first_start_linux (cmake/XbeRecomp-linux.cmake): cmake -DIN=<recipe_in.txt> -DOUT=<dist> -P linux_recipe.cmake
# It copies the driver, xbe_recomp, the runtime's object files, libSDL3.a, the headers the generated code includes, the
# recompiler config and the xdk folder, and writes recipe/recipe.txt, the text the driver (runtime/linux/first_start_linux.cpp)
# reads. recipe.txt is one "key value" per line; the flag lines use $RECIPE (the recipe folder) and $GEN (the folder the
# recompiler writes to), which the driver replaces. No generated code goes into dist.
cmake_minimum_required(VERSION 3.25)

file(STRINGS ${IN} lines)
set(objs "")
foreach(line IN LISTS lines)
    if(line MATCHES "^([a-z_0-9]+) (.*)$")
        set(key ${CMAKE_MATCH_1})
        set(val ${CMAKE_MATCH_2})
        if(key STREQUAL "objs")
            list(APPEND objs ${val})   # a ;-joined list of absolute paths
        else()
            set(in_${key} "${val}")
        endif()
    endif()
endforeach()
list(FILTER objs EXCLUDE REGEX "^$")

set(R ${OUT}/recipe)
file(MAKE_DIRECTORY ${OUT} ${R})
file(REMOVE_RECURSE ${R}/objs ${R}/libs ${R}/runtime ${R}/xdk)   # our own output folders, rebuilt below
file(MAKE_DIRECTORY ${R}/objs ${R}/libs ${R}/runtime/cpu ${R}/config)

file(COPY_FILE ${in_driver} ${OUT}/crimsonskies ONLY_IF_DIFFERENT)
file(COPY_FILE ${in_xbe_recomp} ${OUT}/xbe_recomp ONLY_IF_DIFFERENT)
file(COPY_FILE ${in_config} ${R}/config/game.toml ONLY_IF_DIFFERENT)
file(COPY ${in_runtime_cpu}/x86_context.h ${in_runtime_cpu}/x86_ops.h DESTINATION ${R}/runtime/cpu)
file(COPY ${in_runtime_cpu}/freestanding DESTINATION ${R}/runtime/cpu)
file(COPY ${in_xdk} DESTINATION ${R}/ PATTERN "*.md" EXCLUDE)
get_filename_component(xdk_name ${in_xdk} NAME)
if(NOT xdk_name STREQUAL "xdk")
    file(RENAME ${R}/${xdk_name} ${R}/xdk)
endif()

set(ids "")
set(n 0)
set(obj_lines "")
foreach(o IN LISTS objs)
    math(EXPR n "${n}+1")
    string(LENGTH "${n}" len)
    set(num ${n})
    while(len LESS 3)
        set(num "0${num}")
        string(LENGTH "${num}" len)
    endwhile()
    get_filename_component(base ${o} NAME)
    file(COPY_FILE ${o} ${R}/objs/${num}-${base})
    file(SHA1 ${o} h)
    string(APPEND ids "${h}")
    string(APPEND obj_lines "obj objs/${num}-${base}\n")
endforeach()
file(COPY_FILE ${in_sdl_lib} ${R}/libs/libSDL3.a)
file(SHA1 ${in_sdl_lib} h)
string(APPEND ids "${h}")
string(SHA1 host_id "${ids}")

file(GLOB_RECURSE xdk_files ${R}/xdk/*)
list(SORT xdk_files)
set(xids "")
foreach(f IN LISTS xdk_files)
    file(SHA1 ${f} h)
    string(APPEND xids "${h}")
endforeach()
string(SHA1 xdk_id "${xids}")

file(SHA1 ${in_gen_dir}/image_symbols.h sym1)
file(SHA1 ${in_gen_dir}/hook_exports.h sym2)

# the flags of the generated code, as the build uses them (cmake/XbeRecomp-linux.cmake, ${target}_gen): the -O of the
# build type is dropped, XBE_GEN_OPT stays
separate_arguments(cx NATIVE_COMMAND "${in_cxxflags}")
set(flag_lines "")
foreach(f IN LISTS cx)
    if(NOT f MATCHES "^-O")
        string(APPEND flag_lines "cflag ${f}\n")
    endif()
endforeach()
foreach(f -std=c++20 ${in_opt} -fno-strict-aliasing -ffp-contract=off -nostdinc -nostdinc++ -w -DNDEBUG -DX86_GAME_CODE
        -isystem $RECIPE/runtime/cpu/freestanding -I$RECIPE/runtime -I$GEN)
    string(APPEND flag_lines "cflag ${f}\n")
endforeach()
set(link_lines "")
foreach(f IN LISTS cx)
    if(NOT f MATCHES "^-O")
        string(APPEND link_lines "lflag ${f}\n")
    endif()
endforeach()
string(APPEND link_lines "lflag -pthread\n")

file(WRITE ${R}/recipe.txt.tmp
"# written by cmake/linux_recipe.cmake: the first-start driver's compile and link recipe
version ${in_version}
game_exe ${in_game_exe}
host_id ${host_id}
xdk_id ${xdk_id}
gen_file_sha1 image_symbols.h ${sym1}
gen_file_sha1 hook_exports.h ${sym2}
${flag_lines}${link_lines}${obj_lines}lib libs/libSDL3.a
syslib -lpthread
syslib -ldl
syslib -lm
")
file(RENAME ${R}/recipe.txt.tmp ${R}/recipe.txt)
message(STATUS "first-start folder: ${OUT} (${n} objects, host ${host_id})")
