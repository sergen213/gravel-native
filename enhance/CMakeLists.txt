# Building Gravel Native from source: this is the one list of what it is made from, each at the exact version we use.
#
# Install a C++20 compiler, CMake 3.22+, make, git, curl, patch, Python 3.10+, glslangValidator, the Vulkan, X11 and Xrandr
# development files, pkg-config, flex, bison and Perl's JSON module. In the folder that holds `gravel-native`, run the lines below with
# `bash -c "$(sed -n 's/^#   //p' gravel-native/enhance/CMakeLists.txt)"`. They put the sources in `deps` next to it and the shader
# converter's libraries and headers in `gravel-native/build/compiler`.
#
#   set -e
#   get() { # folder, address, commit, only these paths
#     git clone -q --filter=blob:none --no-checkout "$2" "deps/$1"
#     if [ $# -gt 3 ]; then git -C "deps/$1" sparse-checkout set "${@:4}"; fi
#     git -C "deps/$1" checkout -q --detach "$3"
#   }
#   get etiyami https://github.com/sergen213/etiyami.git 3234fd6595af35bdf39f3ef3939385d1ba0a867e third_party/fidelityfx-sdk tools
#   get openunderworld https://github.com/sergen213/openunderworld.git e307d9e00ce3e2e0898a777eda6ec4938c8ddc3e src/render/vk third_party/cortao
#   get fsr4up-vk https://github.com/auz466/fsr4up-vk.git bef010431d775de1d07e1145d387798ecf84c47b
#   get volk https://github.com/zeux/volk.git 14a0f437cd0991f7615044b0664d2fc297e95363                   # 1.4.370
#   get Vulkan-Headers https://github.com/KhronosGroup/Vulkan-Headers.git ca4ece43971296ea761ab4d80425b2bdc142db71 include
#   get SPIRV-Headers https://github.com/KhronosGroup/SPIRV-Headers.git fb1379425b16e58dcbdda7be0f8604a7f5cdce78  # 1.4.370
#   get SPIRV-Tools https://github.com/KhronosGroup/SPIRV-Tools.git 340b4c41f92610d914abbf3754ba2354856a580f      # 1.4.370
#   curl -fsSL -o deps/amd_fidelityfx_upscaler_vk.dll https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/raw/v2.4.0/Kits/FidelityFX/signedbin/amd_fidelityfx_upscaler_vk.dll
#   curl -fsSL -o deps/vkd3d-2.1.tar.xz https://dl.winehq.org/vkd3d/source/vkd3d-2.1.tar.xz
#   echo '7510146aff2adfb4ae07ab890701a607e5ff7c66e57100cfc9f630ec92eeda6a  deps/vkd3d-2.1.tar.xz' | sha256sum -c
#   tar -C deps -xf deps/vkd3d-2.1.tar.xz
#   prefix=$PWD/gravel-native/build/compiler/usr
#   mkdir -p "$prefix/include" "$prefix/lib"
#   cp -r deps/Vulkan-Headers/include/* deps/SPIRV-Headers/include/* deps/SPIRV-Tools/include/* "$prefix/include/"
#   export CPATH="$prefix/include"    # also for `make`: the headers of most distributions are older
#   cmake -S deps/SPIRV-Tools -B deps/SPIRV-Tools/build -DCMAKE_BUILD_TYPE=Release -DSPIRV_SKIP_TESTS=ON -DSPIRV-Headers_SOURCE_DIR="$PWD/deps/SPIRV-Headers"
#   cmake --build deps/SPIRV-Tools/build --target SPIRV-Tools-shared -j4
#   cp deps/SPIRV-Tools/build/source/libSPIRV-Tools-shared.so "$prefix/lib/"
#   (cd deps/vkd3d-2.1 && ./configure -q CFLAGS=-O2 --prefix="$prefix" --disable-static --disable-tests --disable-demos --without-ncurses --without-opengl --without-xcb && make -j4 install)
#   make -C gravel-native -j4 all build/compile
#
# Sources kept elsewhere are named with -DYAMI=, -DUNDERWORLD=, -DFSR4UP=, -DFSR4UP_AMD_DLL= and -DVOLK_DIR= in
# `cmake -S enhance -B build/enhance`, once. -DBLOBS=ffx_shader_blobs.cpp reuses the FSR 3 shaders of an earlier build.
cmake_minimum_required(VERSION 3.22)
project(gravel_enhance LANGUAGES C CXX ASM)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

set(deps "${CMAKE_CURRENT_SOURCE_DIR}/../../deps")
set(YAMI "${deps}/etiyami" CACHE PATH "ETI Yami source tree with the FidelityFX SDK")
set(UNDERWORLD "${deps}/openunderworld" CACHE PATH "OpenUnderworld source for Anti-Lag and CORTAO")
set(FSR4UP "${deps}/fsr4up-vk" CACHE PATH "Pinned fsr4up-vk source tree")
set(FSR4UP_AMD_DLL "${deps}/amd_fidelityfx_upscaler_vk.dll"
    CACHE FILEPATH "AMD FSR SDK 2.4.0 Vulkan upscaler (build-time data only, never run)")
set(VOLK_DIR "${deps}/volk" CACHE PATH "volk source tree")
set(BLOBS "" CACHE FILEPATH "Pre-generated FSR 3 shaders; empty builds them from ETI Yami")
foreach(need "YAMI|/third_party/fidelityfx-sdk/yami/ffx_compat.h" "UNDERWORLD|/third_party/cortao/LICENSE"
        "FSR4UP|/src/fsr4up.cpp" "FSR4UP_AMD_DLL|" "VOLK_DIR|/volk.c")
    string(REPLACE "|" ";" need "${need}")
    list(GET need 0 name)
    list(GET need 1 file)
    if(NOT EXISTS "${${name}}${file}")
        message(FATAL_ERROR "Missing ${${name}}${file}\nThe top of enhance/CMakeLists.txt says how to get it. If you have it elsewhere, set -D${name}=.")
    endif()
endforeach()
find_program(GLSLANG glslangValidator REQUIRED)
find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
add_subdirectory(sotr)

set(CORTAO "${UNDERWORLD}/third_party/cortao")
set(CORTAO_TABLE "${CORTAO}/tables/occluder/24x24x16x16_R16_UINT.bin")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CORTAO_TABLE} ${CORTAO}/LICENSE)
file(READ ${CORTAO_TABLE} table HEX)
string(REGEX REPLACE "(..)" "0x\\1," table "${table}")
file(READ ${CORTAO}/LICENSE notice)
file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/cortao_table.h CONTENT
    "[[gnu::used]] constexpr char cortaoLicense[] = R\"MIT(${notice})MIT\";\nconstexpr unsigned char occluders[] = {${table}};\n")

# Every folder is one module. check*.cpp are programs of their own, name.comp, .geom, .vert and .frag become name.comp.h and so on
# with the array `name`.
set(modules upscale present latency occlusion rays)
set(sources core.cpp sotr/memory.cpp sotr/completion.cpp ${VOLK_DIR}/volk.c)
set(checks check.cpp)
set(shaders)
foreach(module IN LISTS modules)
    file(GLOB found CONFIGURE_DEPENDS ${module}/*.cpp)
    foreach(source IN LISTS found)
        if(source MATCHES "/check[^/]*$")
            list(APPEND checks ${source})
        else()
            list(APPEND sources ${source})
        endif()
    endforeach()
    file(GLOB found CONFIGURE_DEPENDS ${module}/*.comp ${module}/*.geom ${module}/*.vert ${module}/*.frag)
    foreach(source IN LISTS found)
        get_filename_component(name ${source} NAME_WE)
        get_filename_component(file ${source} NAME)
        set(header ${CMAKE_CURRENT_BINARY_DIR}/shaders/${file}.h)
        add_custom_command(OUTPUT ${header}
            COMMAND ${GLSLANG} -V --quiet --target-env vulkan1.3 -I${CORTAO}/src/shaders --vn ${name}
                --depfile ${header}.d -o ${header} ${source}
            DEPENDS ${source} DEPFILE ${header}.d VERBATIM)
        list(APPEND shaders ${header})
    endforeach()
endforeach()
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/shaders)
add_custom_target(shaders DEPENDS ${shaders})

add_library(modules OBJECT ${sources})
add_dependencies(modules shaders)
target_include_directories(modules PUBLIC . ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_BINARY_DIR}/shaders
    ${VOLK_DIR} ${UNDERWORLD}/src/render/vk)
target_compile_definitions(modules PUBLIC VK_NO_PROTOTYPES)
target_compile_options(modules PUBLIC -Wall -Wextra -Wno-missing-field-initializers)
target_link_libraries(modules PUBLIC ffx fsr4 ${CMAKE_DL_LIBS})

add_library(enhance SHARED)
target_link_libraries(enhance PRIVATE modules)
set_target_properties(enhance PROPERTIES PREFIX "" OUTPUT_NAME gravel-enhance)
# Never unloaded: hooks and threads may still run in it.
target_link_options(enhance PRIVATE -Wl,-z,defs -Wl,-Bsymbolic -Wl,-z,nodelete)

# With the modules' own objects, so a check can look inside and stand between them and the driver.
foreach(source IN LISTS checks)
    get_filename_component(name ${source} NAME_WE)
    get_filename_component(folder ${source} DIRECTORY)
    get_filename_component(folder "${folder}" NAME)
    if(folder)
        set(name ${folder}_${name})
    endif()
    add_executable(${name} ${source})
    target_compile_options(${name} PRIVATE -UNDEBUG)
    target_link_libraries(${name} PRIVATE modules)
endforeach()
