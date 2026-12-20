cmake_minimum_required(VERSION 3.16)
project(MBVIO LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(OpenGL REQUIRED)
find_package(GLUT REQUIRED)

add_library(mbvio_covariance_propagation src/CovariancePropagation.cpp)
target_include_directories(mbvio_covariance_propagation PUBLIC include)
target_link_libraries(mbvio_covariance_propagation PUBLIC Eigen3::Eigen)

add_executable(mbvio_app
    src/main.cpp
    src/Observer.cpp
    src/EurocReader.cpp
    src/TrajectoryAlignment.cpp
    src/TrajectoryVisualizer.cpp
    mft/src/MonocularTracker.cpp
)
target_include_directories(mbvio_app PRIVATE
    include mft/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(mbvio_app PRIVATE
    mbvio_covariance_propagation Eigen3::Eigen ${OpenCV_LIBS}
    yaml-cpp ${OPENGL_LIBRARIES} ${GLUT_LIBRARIES})
target_compile_definitions(mbvio_app PRIVATE
    MBVIO_FRAME_TIMING=1
    MBVIO_SETTINGS_PATH="${CMAKE_CURRENT_SOURCE_DIR}/config/settings.yaml")

