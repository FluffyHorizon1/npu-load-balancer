@echo off
rem Build npu-lb.exe (Release) and assemble the portable folder.
rem Usage: scripts\build.cmd <path-to-extracted-openvino_genai_windows_2026.5.0.0_x86_64>
rem Needs: Visual Studio 2022 (or Build Tools) with the C++ workload. CMake/Ninja bundled with VS are used if not on PATH.
setlocal
set SDK=%~1
if "%SDK%"=="" (echo Usage: scripts\build.cmd ^<OpenVINO GenAI archive folder^> & exit /b 1)
set VSWHERE="%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%i in (`%VSWHERE% -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VSROOT=%%i
if "%VSROOT%"=="" (echo Visual Studio C++ tools not found & exit /b 1)
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set PATH=%VSROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VSROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%
cd /d "%~dp0.."
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DOpenVINOGenAI_DIR="%SDK%\runtime\cmake" -DOpenVINO_DIR="%SDK%\runtime\cmake" -DOV_SDK_ROOT="%SDK%" || exit /b 1
cmake --build build || exit /b 1
cmake --install build --prefix dist\npu-lb || exit /b 1
echo Portable folder: %CD%\dist\npu-lb
