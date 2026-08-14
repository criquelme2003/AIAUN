cmake_minimum_required(VERSION 4.4.2)

project(aiaun LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CUDA_ARCHITECTURES "75")

find_package(rmm 26.08.00)

find_package(CUDAToolkit REQUIRED)

add_executable(main main.cu)
target_link_libraries(main PUBLIC rmm::rmm)
target_link_libraries(main PRIVATE CUDA::cublas)
target_include_directories(main PUBLIC "operators")

