cmake_minimum_required(VERSION 3.16)
project(yolo-demo VERSION 1.0.0 LANGUAGES CXX)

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
find_package(OpenCV REQUIRED HINTS /opt/opencv-spacemit/lib/cmake/opencv4)

# yaml-cpp for config parsing
find_package(yaml-cpp REQUIRED)

# MPP (Media Processing Platform)
find_library(MPP_LIB mpp HINTS /usr/lib /usr/local/lib)
if(NOT MPP_LIB)
    message(FATAL_ERROR "libmpp.so not found. Install spacemit-mpp package.")
endif()

set(MPP_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../mpp/include"
    CACHE PATH "MPP include directory")

# Vision SDK (ai-sdk)
find_library(VISION_LIB vision HINTS /usr/lib /usr/local/lib)
if(NOT VISION_LIB)
    message(FATAL_ERROR "libvision.so not found. Build ai-sdk vision module first.")
endif()

set(VISION_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../ai-sdk/vision/include"
    CACHE PATH "Vision SDK include directory")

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
    src/core/pipeline_manager.cpp
    src/core/inference_worker.cpp
    src/core/model_manager.cpp
    src/core/file_source.cpp
)

set(UI_SOURCES
    src/ui/main_window.cpp
    src/ui/video_grid.cpp
    src/ui/video_widget.cpp
    src/ui/gl_video_widget.cpp
    src/ui/control_panel.cpp
    src/ui/stats_panel.cpp
)

set(UTILS_SOURCES
    src/utils/frame_converter.cpp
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
    ${MPP_INCLUDE_DIR}
    ${VISION_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(${PROJECT_NAME} PRIVATE
    Qt5::Widgets
    Qt5::Core
    Qt5::Gui
    Qt5::OpenGL
    ${OpenCV_LIBS}
    ${MPP_LIB}
    ${VISION_LIB}
    yaml-cpp
    pthread
)

# ============================================================================
# Install
# ============================================================================

install(TARGETS ${PROJECT_NAME} DESTINATION bin)
install(DIRECTORY configs/ DESTINATION share/${PROJECT_NAME}/configs)
install(FILES resources/icons/yolo-demo.png DESTINATION share/icons/hicolor/128x128/apps)
install(FILES debian/yolo-demo.desktop DESTINATION share/applications)
