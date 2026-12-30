# The compiled helpers of the add-on, one library for each area that is loaded on its own:
#   geometry   engine_*.cpp   searches and sums of the engine steps
#   voxels     solid_*.cpp    the clean surface, with OpenVDB and oneTBB inside
#   reflow     the others     the steps from the quads of the engine to the final ones
# SOURCES is the folder with the fetched sources (scripts/build_retopology_engine.py).
cmake_minimum_required(VERSION 3.22)
project(wf_create_native CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_SHARED_LIBRARY_PREFIX "")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
find_package(Threads REQUIRED)

function(add_helper_library name)
  add_library(${name} SHARED ${ARGN})
  # A multiplication and a sum joined in one step round only once, and the quads depend on the last
  # digit: the numbers have to be the same on every processor and with every compiler.
  target_compile_options(${name} PRIVATE -Wall -Wextra -Wno-unused-function -ffp-contract=off)
  if(WIN32)
    target_compile_definitions(${name} PRIVATE _USE_MATH_DEFINES)
    target_link_options(${name} PRIVATE -static)
  else()
    target_link_options(${name} PRIVATE -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL
                        -Wl,-Bsymbolic -Wl,-z,defs)
  endif()
  target_link_libraries(${name} PRIVATE Threads::Threads)
endfunction()

# GCC does not keep the stack aligned for AVX on Windows (its bug 54412).
if(WIN32)
  set(UNALIGNED_MOVES -Wa,-muse-unaligned-vector-move)
endif()

file(GLOB GEOMETRY CONFIGURE_DEPENDS engine_*.cpp)
file(GLOB VOXELS CONFIGURE_DEPENDS solid_*.cpp)
file(GLOB REFLOW CONFIGURE_DEPENDS *.cpp)
list(REMOVE_ITEM REFLOW ${GEOMETRY} ${VOXELS})

add_helper_library(geometry ${GEOMETRY})

if(REFLOW)
  add_helper_library(reflow ${REFLOW})
  target_compile_options(reflow PRIVATE -march=x86-64-v3 ${UNALIGNED_MOVES})
endif()

set(OPENVDB ${SOURCES}/libs/openvdb/openvdb/openvdb)
set(ONETBB ${SOURCES}/libs/oneTBB)
set(OpenVDB_MAJOR_VERSION 13)
set(OpenVDB_MINOR_VERSION 0)
set(OpenVDB_PATCH_VERSION 0)
set(OPENVDB_ABI_VERSION_NUMBER 13)
math(EXPR OPENVDB_PACKED_VERSION "${OpenVDB_MAJOR_VERSION} << 24")
configure_file(${OPENVDB}/version.h.in ${CMAKE_BINARY_DIR}/openvdb/openvdb/version.h)

# Only what grids of floats need.
set(OPENVDB_PARTS
    points/StreamCompression Grid Metadata MetaMap Platform math/Maps math/Transform math/Half
    math/Proximity math/QuantizedUnitVec io/Archive io/Compression io/GridDescriptor io/File
    io/Queue io/Stream io/TempFile io/DelayedLoadMetadata util/Formats util/Assert)
list(TRANSFORM OPENVDB_PARTS PREPEND ${OPENVDB}/)
list(TRANSFORM OPENVDB_PARTS APPEND .cc)
file(GLOB ONETBB_PARTS ${ONETBB}/src/tbb/*.cpp)
list(REMOVE_ITEM ONETBB_PARTS ${ONETBB}/src/tbb/tbb_bind.cpp)

add_library(onetbb STATIC ${ONETBB_PARTS})
target_include_directories(onetbb SYSTEM PUBLIC ${ONETBB}/include)
target_compile_options(onetbb PRIVATE -w -mwaitpkg -mrtm)
target_compile_definitions(onetbb PRIVATE __TBB_BUILD=1 PUBLIC __TBB_DYNAMIC_LOAD_ENABLED=0
                           __TBB_SOURCE_DIRECTLY_INCLUDED=0)
target_link_libraries(onetbb PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

add_library(openvdb STATIC ${OPENVDB_PARTS})
target_include_directories(openvdb SYSTEM PUBLIC ${CMAKE_BINARY_DIR}/openvdb
                           ${CMAKE_BINARY_DIR}/openvdb/openvdb ${OPENVDB}/..)
target_compile_options(openvdb PRIVATE -w PUBLIC -Wno-psabi -fno-math-errno -ffp-contract=off
                       ${UNALIGNED_MOVES})
target_compile_definitions(openvdb PUBLIC OPENVDB_STATICLIB)
target_link_libraries(openvdb PUBLIC onetbb)

add_helper_library(voxels ${VOXELS})
target_link_libraries(voxels PRIVATE openvdb)
target_link_options(voxels PRIVATE -Wl,--gc-sections)
