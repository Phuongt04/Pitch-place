cmake_minimum_required(VERSION 3.21)
project(line2dup_capi C CXX)

# line2dup_c.dll: C API of the line2Dup matcher in ../shape_based_matching, for C# and
# other languages. Use build.bat (Windows) or:
#   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR=<folder of OpenCVConfig.cmake>
#   cmake --build build
# Output: bin/line2dup_c.dll (+ line2dup_c.lib import library) and the OpenCV DLL(s).

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(LINE2DUP_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../shape_based_matching"
    CACHE PATH "Folder containing line2Dup.cpp and its CMakeLists.txt")
option(LINE2DUP_C_BUILD_TESTS "Build tests/test_capi.c" ON)

# line2Dup stays a static library, linked into the DLL: only the C API is exported.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(LINE2DUP_BUILD_TEST OFF CACHE BOOL "" FORCE)
set(LINE2DUP_BUILD_BENCH OFF CACHE BOOL "" FORCE)
add_subdirectory(${LINE2DUP_SOURCE_DIR} line2Dup)

add_library(line2dup_c SHARED
    include/line2dup_c.h
    src/line2dup_c.cpp
    src/shape_model.cpp
    src/shape_model.h
    src/json.h)
target_include_directories(line2dup_c PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_definitions(line2dup_c PRIVATE LINE2DUP_C_BUILD)
target_link_libraries(line2dup_c PRIVATE line2Dup)
set_target_properties(line2dup_c PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(MSVC)
    target_compile_options(line2dup_c PRIVATE /utf-8)
endif()

# everything the C# side needs goes to bin/
set(LINE2DUP_C_BIN "${CMAKE_CURRENT_SOURCE_DIR}/bin")
foreach(kind RUNTIME LIBRARY ARCHIVE)
    set_target_properties(line2dup_c PROPERTIES ${kind}_OUTPUT_DIRECTORY "${LINE2DUP_C_BIN}")
    foreach(cfg IN LISTS CMAKE_CONFIGURATION_TYPES)
        string(TOUPPER "${cfg}" CFG)
        set_target_properties(line2dup_c PROPERTIES ${kind}_OUTPUT_DIRECTORY_${CFG} "${LINE2DUP_C_BIN}")
    endforeach()
endforeach()

if(WIN32)
    # the OpenCV DLL(s) next to line2dup_c.dll
    add_custom_command(TARGET line2dup_c POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:line2dup_c> "${LINE2DUP_C_BIN}"
        COMMAND_EXPAND_LISTS)
endif()

if(LINE2DUP_C_BUILD_TESTS)
    add_executable(test_capi tests/test_capi.c)
    target_link_libraries(test_capi PRIVATE line2dup_c)
    set_target_properties(test_capi PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${LINE2DUP_C_BIN}")
    foreach(cfg IN LISTS CMAKE_CONFIGURATION_TYPES)
        string(TOUPPER "${cfg}" CFG)
        set_target_properties(test_capi PROPERTIES RUNTIME_OUTPUT_DIRECTORY_${CFG} "${LINE2DUP_C_BIN}")
    endforeach()
endif()
