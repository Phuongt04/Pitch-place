@echo off
rem Build the line2dup Python module (Release, MSVC x64, Ninja) into line2dup\.
rem Usage: build.bat [OpenCV_DIR]
rem   OpenCV_DIR = folder containing OpenCVConfig.cmake
rem   (default E:/Lab/opencv/build/x64/vc16/lib, or the OpenCV_DIR environment variable)
setlocal
set "HERE=%~dp0"
set "OCV=%~1"
if "%OCV%"=="" set "OCV=%OpenCV_DIR%"
if "%OCV%"=="" set "OCV=E:/Lab/opencv/build/x64/vc16/lib"

rem --- MSVC environment (skipped when already in a developer prompt) ---
if defined VCToolsInstallDir goto have_msvc
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto no_msvc
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR goto no_msvc
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 || goto no_msvc
:have_msvc

rem --- Python and pybind11 ---
set "PYEXE="
for /f "usebackq delims=" %%i in (`python -c "import sys; print(sys.executable)"`) do set "PYEXE=%%i"
if not defined PYEXE (
    echo Python not found on PATH.
    exit /b 1
)
set "PYBIND11_DIR="
for /f "usebackq delims=" %%i in (`python -m pybind11 --cmakedir 2^>nul`) do set "PYBIND11_DIR=%%i"
if not defined PYBIND11_DIR (
    echo pybind11 is missing: python -m pip install pybind11
    exit /b 1
)

echo Python : %PYEXE%
echo OpenCV : %OCV%
cmake -S "%HERE%." -B "%HERE%build" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
    "-DOpenCV_DIR=%OCV%" "-Dpybind11_DIR=%PYBIND11_DIR%" "-DPython_EXECUTABLE=%PYEXE%" || exit /b 1
cmake --build "%HERE%build" || exit /b 1
echo.
echo OK: module built in %HERE%line2dup
exit /b 0

:no_msvc
echo Visual Studio with the C++ x64 tools was not found.
exit /b 1
