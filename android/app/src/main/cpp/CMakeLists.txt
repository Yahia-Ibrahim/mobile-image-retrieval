cmake_minimum_required(VERSION 3.10)

project(faiss_jni)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find FAISS library
# Point to the directory containing libfaiss.so
set(FAISS_LIB_DIR "${CMAKE_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}")

# Include directories
# Use local stub headers in cpp/faiss/ directory
include_directories(
        ${CMAKE_SOURCE_DIR}
)

# Add FAISS as a prebuilt shared library
add_library(faiss SHARED IMPORTED)
set_target_properties(faiss PROPERTIES
        IMPORTED_LOCATION ${FAISS_LIB_DIR}/libfaiss.so
)

# Create our JNI library
add_library(faiss_jni SHARED
        faiss_search.cpp
        faiss_jni.cpp
)

# Link libraries
target_link_libraries(faiss_jni
        faiss
        android
        log
)

# Additional compiler flags
target_compile_options(faiss_jni PRIVATE
        -Wall
        -Wextra
        -O3
)