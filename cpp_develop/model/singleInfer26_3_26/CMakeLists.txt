cmake_minimum_required(VERSION 3.5.0)
project(SingleFrameEnhance26_3_26)

# HailoRT SDK
find_package(HailoRT 4.18.0 EXACT REQUIRED)

# OpenCV
find_package(OpenCV REQUIRED)

# Executable
add_executable(enhance enhance.cpp)

# Link libraries
target_link_libraries(enhance
    PRIVATE
        HailoRT::libhailort
        ${OpenCV_LIBS}
)

# Windows compatibility
if(WIN32)
    target_compile_options(enhance PRIVATE
        /DWIN32_LEAN_AND_MEAN
        /DNOMINMAX
        /wd4201 /wd4251
    )
endif()

# C++ standard
set_target_properties(enhance PROPERTIES CXX_STANDARD 17)
