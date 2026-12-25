cmake_minimum_required(VERSION 3.24)
project(mycodec LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 75 86)

if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
endif()

option(MYCODEC_NVTX "Znaczniki NVTX i numery linii dla Nsight" OFF)

find_package(OpenMP REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_executable(hello_cpu src/hello_cpu.cpp)

add_executable(hello_omp src/hello_omp.cpp)
target_link_libraries(hello_omp PRIVATE OpenMP::OpenMP_CXX)

add_executable(hello_cuda src/hello_cuda.cu)

add_library(codec_core STATIC
    src/cli.cpp
    src/timing.cpp
    src/video_io.cpp
    src/tables.cpp
    src/stages_cpu.cpp
    src/huffman.cpp
    src/jpeg_writer.cpp
    src/gpu_stages.cu
    src/me/me_cli.cpp
    src/pframe_cli.cpp
    src/me/me_io.cpp
    src/me/me_cpu.cpp
    src/me/me_metrics.cpp
    src/me/me_gpu.cu)
if(MSVC)
    set_source_files_properties(src/me/me_cpu.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/Qvec-report:2")
else()
    set_source_files_properties(src/me/me_cpu.cpp PROPERTIES COMPILE_OPTIONS "-mavx2")
endif()
target_include_directories(codec_core PUBLIC src)
target_compile_options(codec_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_link_libraries(codec_core PUBLIC OpenMP::OpenMP_CXX CUDA::cudart_static)

if(MYCODEC_NVTX)
    target_compile_definitions(codec_core PUBLIC MYCODEC_NVTX)
    target_compile_options(codec_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>)
endif()

add_executable(mycodec src/main.cpp)
target_link_libraries(mycodec PRIVATE codec_core)

add_executable(test_stages tests/test_stages.cpp)
target_link_libraries(test_stages PRIVATE codec_core)

add_executable(test_stream tests/test_stream.cpp)
target_link_libraries(test_stream PRIVATE codec_core)

add_executable(test_video_io tests/test_video_io.cpp)
target_link_libraries(test_video_io PRIVATE codec_core)

add_executable(test_gpu tests/test_gpu.cpp)
target_link_libraries(test_gpu PRIVATE codec_core)

add_executable(test_me tests/test_me.cpp)
target_link_libraries(test_me PRIVATE codec_core)

add_executable(test_pframe tests/test_pframe.cpp)
target_link_libraries(test_pframe PRIVATE codec_core)

add_executable(test_me_gpu tests/test_me_gpu.cpp)
target_link_libraries(test_me_gpu PRIVATE codec_core)