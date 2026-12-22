cmake_minimum_required(VERSION 3.21)
project(line2dup_python CXX)

# Python module for the line2Dup shape-based matcher in ../shape_based_matching.
# Use build.bat (Windows) or:
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR=... \
#         -Dpybind11_DIR=$(python -m pybind11 --cmakedir) -DPython_EXECUTABLE=$(which python)
#   cmake --build build

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(LINE2DUP_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../shape_based_matching"
    CACHE PATH "Folder containing line2Dup.cpp and its CMakeLists.txt")

# The static library ends up inside a shared module.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(LINE2DUP_BUILD_TEST OFF CACHE BOOL "" FORCE)
set(LINE2DUP_BUILD_BENCH OFF CACHE BOOL "" FORCE)
add_subdirectory(${LINE2DUP_SOURCE_DIR} line2Dup)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_line2dup src/bindings.cpp)
target_link_libraries(_line2dup PRIVATE line2Dup)

# In-place build: the extension goes into the line2dup/ package folder,
# so `import line2dup` works from this directory without installing anything.
set(LINE2DUP_PACKAGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/line2dup")
set_target_properties(_line2dup PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${LINE2DUP_PACKAGE_DIR}")
foreach(cfg IN LISTS CMAKE_CONFIGURATION_TYPES)
    string(TOUPPER "${cfg}" CFG)
    set_target_properties(_line2dup PROPERTIES LIBRARY_OUTPUT_DIRECTORY_${CFG} "${LINE2DUP_PACKAGE_DIR}")
endforeach()

# Windows does not search PATH for the dependencies of an extension module,
# but it does search the module's own folder: copy the OpenCV DLL(s) there
# (not pythonXY.dll, which the interpreter has already loaded).
if(WIN32)
    add_custom_command(TARGET _line2dup POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<FILTER:$<TARGET_RUNTIME_DLLS:_line2dup>,EXCLUDE,[Pp][Yy][Tt][Hh][Oo][Nn][0-9]*_?d?\\.dll$>"
                $<TARGET_FILE_DIR:_line2dup>
        COMMAND_EXPAND_LISTS)
endif()
