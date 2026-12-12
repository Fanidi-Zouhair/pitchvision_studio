cmake_minimum_required(VERSION 3.20)
project(pitchvision_backend_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP)

add_executable(pitchvision-backend-cpp
    src/main.cpp
)

target_include_directories(pitchvision-backend-cpp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

target_compile_definitions(pitchvision-backend-cpp PRIVATE
    _WIN32_WINNT=0x0A00
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    CPPHTTPLIB_NO_EXCEPTIONS=0
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(pitchvision-backend-cpp PRIVATE
        -O3
        -march=native
        -ffast-math
        -fno-finite-math-only
        -Wall
        -Wno-unused-function
        -Wno-unknown-pragmas
    )
    if(OpenMP_CXX_FOUND)
        target_link_libraries(pitchvision-backend-cpp PRIVATE OpenMP::OpenMP_CXX)
    endif()
    target_link_libraries(pitchvision-backend-cpp PRIVATE ws2_32 crypt32 bcrypt)
    # Static libgcc/libstdc++ so the executable runs standalone without MinGW DLL path setup
    target_link_options(pitchvision-backend-cpp PRIVATE -static-libgcc -static-libstdc++)
elseif(MSVC)
    target_compile_options(pitchvision-backend-cpp PRIVATE /O2 /arch:AVX2 /EHsc /bigobj)
    target_link_libraries(pitchvision-backend-cpp PRIVATE ws2_32 crypt32 bcrypt)
endif()
