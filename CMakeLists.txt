cmake_minimum_required(VERSION 3.16)
project(npu_load_balancer CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Point OpenVINO_DIR / OpenVINOGenAI_DIR at the extracted "OpenVINO GenAI archive" runtime/cmake folder, e.g.
#   cmake -B build -DOpenVINOGenAI_DIR=C:/sdk/openvino_genai_windows_2026.5.0.0_x86_64/runtime/cmake
find_package(OpenVINOGenAI REQUIRED)

add_executable(npu-lb src/main.cpp)
target_include_directories(npu-lb PRIVATE third_party)
target_link_libraries(npu-lb PRIVATE openvino::genai psapi)
target_compile_definitions(npu-lb PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
  target_compile_options(npu-lb PRIVATE /W3 /utf-8)
endif()

# "install" produces the self-contained portable folder: npu-lb.exe + the OpenVINO runtime DLLs it needs.
set(OV_SDK_ROOT "" CACHE PATH "Root of the extracted OpenVINO GenAI archive (contains runtime/bin/intel64/Release)")
install(TARGETS npu-lb RUNTIME DESTINATION .)
# app-local VC++ runtime (vcruntime140*.dll, msvcp140*.dll) so target PCs need no redistributable install
set(CMAKE_INSTALL_SYSTEM_RUNTIME_DESTINATION .)
set(CMAKE_INSTALL_UCRT_LIBRARIES TRUE)
include(InstallRequiredSystemLibraries)
if(OV_SDK_ROOT)
  install(DIRECTORY "${OV_SDK_ROOT}/runtime/bin/intel64/Release/" DESTINATION . FILES_MATCHING PATTERN "*.dll")
  install(DIRECTORY "${OV_SDK_ROOT}/runtime/3rdparty/tbb/bin/" DESTINATION . FILES_MATCHING PATTERN "tbb*.dll" PATTERN "*debug.dll" EXCLUDE)
endif()
install(FILES README.md LICENSE DESTINATION .)


