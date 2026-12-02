cmake_minimum_required(VERSION 3.16)
project(npu_load_balancer CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(NPU_LB_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)
if(WIN32)
  option(NPU_LB_BUILD_APP "Build npu-lb.exe (requires OpenVINO GenAI)" ON)
else()
  option(NPU_LB_BUILD_APP "Build npu-lb.exe (requires OpenVINO GenAI)" OFF)
endif()

function(npu_lb_apply_warnings target)
  if(MSVC)
    # Angle-bracket headers (STL, nlohmann, OpenVINO) are external so their warnings are not errors.
    target_compile_options(${target} PRIVATE /W4 /utf-8 /external:anglebrackets /external:W0)
    if(NPU_LB_WARNINGS_AS_ERRORS)
      target_compile_options(${target} PRIVATE /WX)
    endif()
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    if(NPU_LB_WARNINGS_AS_ERRORS)
      target_compile_options(${target} PRIVATE -Werror)
    endif()
  endif()
endfunction()

add_library(npu_lb_balance INTERFACE)
target_include_directories(npu_lb_balance INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(npu_lb_balance INTERFACE cxx_std_17)

enable_testing()
find_package(Threads REQUIRED)
add_executable(npu_lb_scheduler_tests tests/scheduler_test.cpp)
target_link_libraries(npu_lb_scheduler_tests PRIVATE npu_lb_balance Threads::Threads)
npu_lb_apply_warnings(npu_lb_scheduler_tests)
add_test(NAME scheduler_balance COMMAND $<TARGET_FILE:npu_lb_scheduler_tests>)

if(NPU_LB_BUILD_APP)
  # Point OpenVINO_DIR / OpenVINOGenAI_DIR at the extracted "OpenVINO GenAI archive" runtime/cmake folder, e.g.
  #   cmake -B build -DOpenVINOGenAI_DIR=C:/sdk/openvino_genai_windows_2026.5.0.0_x86_64/runtime/cmake
  find_package(OpenVINOGenAI REQUIRED)

  add_executable(npu-lb src/main.cpp)
  target_include_directories(npu-lb SYSTEM PRIVATE third_party)
  target_link_libraries(npu-lb PRIVATE npu_lb_balance openvino::genai psapi)
  target_compile_definitions(npu-lb PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  npu_lb_apply_warnings(npu-lb)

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
else()
  message(STATUS "npu-lb executable skipped (NPU_LB_BUILD_APP=OFF). Building the scheduler tests only.")
endif()
