cmake_minimum_required(VERSION 3.15)

project(ShibuyaRin)

# find package yang terinstall di vcpkg package installer
find_package(HDF5 REQUIRED) ## untuk membaca


# cara exekusi nya
add_executable(implementation src/main.cc)

target_link_libraries(implementation PRIVATE HDF5::HDF5)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/models/ridge_model.h5")
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/models/ridge_model.h5"  
    COPYONLY)
endif()