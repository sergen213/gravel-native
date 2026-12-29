# The part of SOTR Native's CMakeLists.txt from `set(embed` to the end of the `ffx` target, unchanged, plus fsr4.cmake.
# The folder above sets the paths.
include(fsr4.cmake)
set(FFX "${YAMI}/third_party/fidelityfx-sdk")
if(NOT EXISTS "${FFX}/yami/ffx_compat.h")
    message(FATAL_ERROR "FidelityFX SDK missing under ${YAMI}. Set -DYAMI=/path/to/etiyami.")
endif()

set(embed "${YAMI}/tools/embed_fsr_shaders.py")
if(NOT EXISTS "${embed}")
    message(FATAL_ERROR "Missing ${embed}. Use a complete ETI Yami checkout.")
endif()
set(gpu "${FFX}/include/FidelityFX/gpu")
file(GLOB_RECURSE gpu_headers CONFIGURE_DEPENDS "${gpu}/*.h")
set(spirv_dir "${CMAKE_CURRENT_BINARY_DIR}/ffx")

# AMD's frame interpolation knows only the middle between two frames. Teach it other times in a private copy, never in
# the supplied SDK.
set(fsr3 "${CMAKE_CURRENT_BINARY_DIR}/fsr3")
set(adapt "${CMAKE_CURRENT_SOURCE_DIR}/fsr3.patch")
set(interpolation include/FidelityFX/host/ffx_frameinterpolation.h src/backends/vk/ffx_vk.cpp
    src/components/frameinterpolation/ffx_frameinterpolation.cpp src/components/frameinterpolation/ffx_frameinterpolation_private.h)
file(GLOB headers RELATIVE "${FFX}" CONFIGURE_DEPENDS "${gpu}/frameinterpolation/*.h")
list(APPEND interpolation ${headers})
set(copies)
foreach(file IN LISTS interpolation)
    list(APPEND copies COMMAND ${CMAKE_COMMAND} -E copy "${FFX}/${file}" "${file}")
    get_filename_component(folder "${fsr3}/${file}" DIRECTORY)
    file(MAKE_DIRECTORY "${folder}")
endforeach()
set(originals ${interpolation})
list(TRANSFORM originals PREPEND "${FFX}/")
list(TRANSFORM interpolation PREPEND "${fsr3}/")
add_custom_command(OUTPUT ${interpolation} ${copies}
    COMMAND "${PATCH}" --batch --fuzz=0 -p1 -i "${adapt}"
    WORKING_DIRECTORY "${fsr3}" DEPENDS ${originals} "${adapt}" VERBATIM)

function(ffx_shaders effect suffix)
    file(GLOB passes CONFIGURE_DEPENDS "${FFX}/src/backends/vk/shaders/${effect}/ffx_${effect}_*.glsl")
    foreach(source IN LISTS passes)
        get_filename_component(stem "${source}" NAME_WE)
        set(output "${spirv_dir}/${stem}${suffix}.spv")
        add_custom_command(OUTPUT "${output}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${spirv_dir}"
            COMMAND "${GLSLANG}" -V --target-env vulkan1.2 -S comp -Os
                -DFFX_GPU=1 -DFFX_GLSL=1 -DFFX_HALF=0 ${ARGN}
                "-I${fsr3}/include/FidelityFX/gpu" "-I${gpu}" "-I${gpu}/${effect}" -o "${output}" "${source}"
            DEPENDS "${source}" ${gpu_headers} ${interpolation} VERBATIM)
        list(APPEND spirv_files "${output}")
    endforeach()
    set(spirv_files ${spirv_files} PARENT_SCOPE)
endfunction()
# Embeds spirv_files. `which` picks the effects with a Python expression, for the tool insists on all their shaders.
function(ffx_embed output which)
    add_custom_command(OUTPUT "${output}"
        COMMAND "${Python3_EXECUTABLE}" -B -c "import sys; sys.path.insert(0, sys.argv.pop(1)); import embed_fsr_shaders as e; e.EFFECTS = [x for x in e.EFFECTS if x[0] ${which} 'FFX_EFFECT_FRAMEINTERPOLATION']; e.main()"
            "${YAMI}/tools" --output "${output}" ${spirv_files}
        DEPENDS "${embed}" ${spirv_files} VERBATIM)
endfunction()

ffx_shaders(frameinterpolation ""
    -DFFX_FRAMEINTERPOLATION_OPTION_UPSAMPLE_SAMPLERS_USE_DATA_HALF=0
    -DFFX_FRAMEINTERPOLATION_OPTION_ACCUMULATE_SAMPLERS_USE_DATA_HALF=0
    -DFFX_FRAMEINTERPOLATION_OPTION_REPROJECT_SAMPLERS_USE_DATA_HALF=1
    -DFFX_FRAMEINTERPOLATION_OPTION_POSTPROCESSLOCKSTATUS_SAMPLERS_USE_DATA_HALF=0
    -DFFX_FRAMEINTERPOLATION_OPTION_UPSAMPLE_USE_LANCZOS_TYPE=2
    -DFFX_FRAMEINTERPOLATION_OPTION_LOW_RES_MOTION_VECTORS=1
    -DFFX_FRAMEINTERPOLATION_OPTION_JITTER_MOTION_VECTORS=0
    -DFFX_FRAMEINTERPOLATION_OPTION_INVERTED_DEPTH=0)
set(interpolation_blobs "${spirv_dir}/interpolation_blobs.cpp")
ffx_embed("${interpolation_blobs}" "==")
# temporal.cpp takes these instead of those in BLOBS.
set_source_files_properties("${interpolation_blobs}" PROPERTIES
    COMPILE_DEFINITIONS "ffxGetPermutationBlobByIndex=interpolationBlob;ffxIsWave64=interpolationWave64")

if(BLOBS)
    if(NOT EXISTS "${BLOBS}")
        message(FATAL_ERROR "No shader source at ${BLOBS}. Set -DBLOBS=/path/to/ffx_shader_blobs.cpp or use -UBLOBS to generate it.")
    endif()
else()
    set(spirv_files)
    # Match ETI Yami's capability clamp and the permutation names checked by embed_fsr_shaders.py.
    foreach(sharpen 0 1)
        foreach(hdr 0 1)
            ffx_shaders(fsr3upscaler ".h${hdr}s${sharpen}"
                -DFFX_FSR3UPSCALER_OPTION_HDR_COLOR_INPUT=${hdr}
                -DFFX_FSR3UPSCALER_OPTION_APPLY_SHARPENING=${sharpen}
                -DFFX_FSR3UPSCALER_OPTION_UPSAMPLE_SAMPLERS_USE_DATA_HALF=0
                -DFFX_FSR3UPSCALER_OPTION_ACCUMULATE_SAMPLERS_USE_DATA_HALF=0
                -DFFX_FSR3UPSCALER_OPTION_REPROJECT_SAMPLERS_USE_DATA_HALF=1
                -DFFX_FSR3UPSCALER_OPTION_POSTPROCESSLOCKSTATUS_SAMPLERS_USE_DATA_HALF=0
                -DFFX_FSR3UPSCALER_OPTION_UPSAMPLE_USE_LANCZOS_TYPE=2
                -DFFX_FSR3UPSCALER_OPTION_REPROJECT_USE_LANCZOS_TYPE=0
                -DFFX_FSR3UPSCALER_OPTION_LOW_RESOLUTION_MOTION_VECTORS=1
                -DFFX_FSR3UPSCALER_OPTION_JITTERED_MOTION_VECTORS=0
                -DFFX_FSR3UPSCALER_OPTION_INVERTED_DEPTH=0)
        endforeach()
    endforeach()
    ffx_shaders(opticalflow "" -DFFX_OPTICALFLOW_OPTION_HDR_COLOR_INPUT=0)
    set(BLOBS "${spirv_dir}/ffx_shader_blobs.cpp")
    ffx_embed("${BLOBS}" "!=")
endif()
add_library(ffx STATIC
    ${FFX}/src/components/fsr3upscaler/ffx_fsr3upscaler.cpp
    ${FFX}/src/components/opticalflow/ffx_opticalflow.cpp
    ${FFX}/src/shared/ffx_assert.cpp ${FFX}/src/shared/ffx_message.cpp
    ${FFX}/src/shared/ffx_breadcrumbs_list.cpp ${FFX}/src/shared/ffx_object_management.cpp
    ${FFX}/yami/yami_ffx_vulkan.cpp ${interpolation} ${interpolation_blobs} ${BLOBS})
target_include_directories(ffx SYSTEM PUBLIC ${fsr3}/include ${FFX}/yami ${FFX}/include)
target_include_directories(ffx PRIVATE ${fsr3}/src/components ${FFX}/src/shared ${FFX}/src/backends/shared ${FFX}/src/components)
target_compile_options(ffx PRIVATE -include${FFX}/yami/ffx_compat.h -w)
set_source_files_properties("${fsr3}/src/backends/vk/ffx_vk.cpp" PROPERTIES
    COMPILE_OPTIONS "-include${CMAKE_CURRENT_SOURCE_DIR}/ffx_backend.hpp")
target_compile_definitions(ffx PUBLIC VK_NO_PROTOTYPES)
