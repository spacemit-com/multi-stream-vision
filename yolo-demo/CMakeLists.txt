cmake_minimum_required(VERSION 3.16)
project(yolo-demo VERSION 1.0.0 LANGUAGES CXX)
include(CTest)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
set(CMAKE_AUTOUIC ON)

# ============================================================================
# Dependencies
# ============================================================================

# Qt5
find_package(Qt5 REQUIRED COMPONENTS Widgets Core Gui OpenGL)

# OpenCV (spacemit variant)
find_package(OpenCV REQUIRED)

# yaml-cpp for config parsing
find_package(yaml-cpp REQUIRED)

# MPP exports its library name and namespaced include paths via pkg-config.
find_package(PkgConfig REQUIRED)
pkg_check_modules(MPP REQUIRED IMPORTED_TARGET spacemit_mpp)

# Prefer the ONNX Runtime headers shipped alongside the SpaceMIT EP header.
# A distro libonnxruntime-dev installation can otherwise select a second version.
find_path(SPACEMIT_ORT_INCLUDE_DIR NAMES spacemit_ort_env.h
    PATH_SUFFIXES onnxruntime)
if(NOT SPACEMIT_ORT_INCLUDE_DIR)
    message(FATAL_ERROR "SpaceMIT EP headers not found. Install spacemit-onnxruntime.")
endif()
find_path(ONNXRUNTIME_INCLUDE_DIR NAMES onnxruntime_cxx_api.h
    HINTS ${SPACEMIT_ORT_INCLUDE_DIR} NO_DEFAULT_PATH)
find_path(ONNXRUNTIME_INCLUDE_DIR NAMES onnxruntime_cxx_api.h
    PATH_SUFFIXES onnxruntime onnxruntime/core/session)
find_library(SPACEMIT_EP_LIB NAMES spacemit_ep)
if(NOT SPACEMIT_EP_LIB)
    message(FATAL_ERROR "SpaceMIT EP lib not found. Install spacemit-onnxruntime.")
endif()
# Use the runtime from the same SDK as the EP before searching distro libraries.
get_filename_component(SPACEMIT_ORT_LIBRARY_DIR ${SPACEMIT_EP_LIB} DIRECTORY)
find_library(ONNXRUNTIME_LIB NAMES onnxruntime
    HINTS ${SPACEMIT_ORT_LIBRARY_DIR} NO_DEFAULT_PATH)
find_library(ONNXRUNTIME_LIB NAMES onnxruntime)
if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR "ONNX Runtime not found. Install spacemit-onnxruntime.")
endif()

# ============================================================================
# Sources
# ============================================================================

set(APP_SOURCES
    src/main.cpp
    src/app/application.cpp
    src/app/config.cpp
)

set(CORE_SOURCES
    src/core/pipeline.cpp
    src/core/display_frame_handoff.h
    src/core/display_frame_handoff.cpp
    src/core/inference_dispatcher.h
    src/core/inference_dispatcher.cpp
    src/core/pipeline_manager.cpp
    src/core/inference_worker.cpp
    src/core/model_catalog.cpp
    src/core/model_manager.cpp
    src/core/postprocessor.cpp
    src/core/file_source.cpp
    src/core/perf_stats.h
    src/core/perf_stats.cpp
    src/core/preprocess_stage.h
    src/core/preprocess_stage.cpp
    src/core/preprocess_scheduler.cpp
)

set(UI_SOURCES
    src/ui/main_window.cpp
    src/ui/video_grid.cpp
    src/ui/gl_video_widget.cpp
    src/ui/control_panel.cpp
    src/ui/stats_panel.cpp
)

set(UTILS_SOURCES
    src/utils/nv12_opencl_preprocessor.cpp
    src/utils/logger.cpp
)

set(ALL_SOURCES
    ${APP_SOURCES}
    ${CORE_SOURCES}
    ${UI_SOURCES}
    ${UTILS_SOURCES}
)

# ============================================================================
# Target
# ============================================================================

add_executable(${PROJECT_NAME} ${ALL_SOURCES} resources/resources.qrc)

target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${ONNXRUNTIME_INCLUDE_DIR}
    ${SPACEMIT_ORT_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(${PROJECT_NAME} PRIVATE
    Qt5::Widgets Qt5::Core Qt5::Gui Qt5::OpenGL
    ${OpenCV_LIBS}
    PkgConfig::MPP
    ${ONNXRUNTIME_LIB}
    ${SPACEMIT_EP_LIB}
    OpenCL
    dl
    yaml-cpp
    pthread
)

if(BUILD_TESTING)
    add_executable(preprocess_scheduler_test
        tests/preprocess_scheduler_test.cpp
        src/core/preprocess_scheduler.cpp
    )
    target_include_directories(preprocess_scheduler_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    add_test(NAME preprocess_scheduler_test COMMAND preprocess_scheduler_test)

    add_executable(frame_rate_limiter_test
        tests/frame_rate_limiter_test.cpp
    )
    target_include_directories(frame_rate_limiter_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    add_test(NAME frame_rate_limiter_test COMMAND frame_rate_limiter_test)

    add_executable(model_catalog_test
        tests/model_catalog_test.cpp
        src/core/model_catalog.cpp
    )
    target_include_directories(model_catalog_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    add_test(NAME model_catalog_test COMMAND model_catalog_test)

    add_executable(postprocessor_test
        tests/postprocessor_test.cpp
        src/core/postprocessor.cpp
    )
    target_include_directories(postprocessor_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${OpenCV_INCLUDE_DIRS}
    )
    target_link_libraries(postprocessor_test PRIVATE
        Qt5::Core
        ${OpenCV_LIBS}
    )
    add_test(NAME postprocessor_test COMMAND postprocessor_test)
endif()

# ============================================================================
# Install
# ============================================================================

install(TARGETS ${PROJECT_NAME} DESTINATION bin)
install(DIRECTORY configs/ DESTINATION share/${PROJECT_NAME}/configs)
install(DIRECTORY assets/ DESTINATION share/${PROJECT_NAME})
install(FILES resources/icons/yolo-demo.svg DESTINATION share/icons/hicolor/scalable/apps)
install(FILES debian/yolo-demo.desktop DESTINATION share/applications)
