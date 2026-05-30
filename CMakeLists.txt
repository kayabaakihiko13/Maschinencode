cmake_minimum_required(VERSION 3.10)
project(DiabetesPredictServer)

set(CMAKE_CXX_STANDARD 17)

# 1. Cari Package
find_package(oatpp CONFIG REQUIRED)
find_package(HDF5 REQUIRED)

# 2. Definisikan Executable (Wajib pakai src/ karena file ada di dalam folder src)
add_executable(diabetes_server src/main.cc)

# 3. Definisikan Target Include (Menggantikan include_directories yang di atas tadi)
target_include_directories(diabetes_server PRIVATE 
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
    ${HDF5_INCLUDE_DIRS}
)

# 4. Link Libraries
target_link_libraries(diabetes_server 
    PRIVATE 
    oatpp::oatpp
    ${HDF5_LIBRARIES}
)