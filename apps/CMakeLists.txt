# OPS applications built through the JIT toolchain (the `*_jit*` executables).
# A separate project, configured by scripts/build_apps.sh against
#   * an installed OPS (OPS_INSTALL: headers, libraries, translator with its Python venv), and
#   * a build of ops-mlir (OPSJIT_BUILD: bin/ops-kernel-import, lib/libopsjit.so),
# with the same compilers as OPS (see scripts/build_ops.sh).
cmake_minimum_required(VERSION 3.20)
project(OPS_JIT_APPS C CXX)

set(OPS_INSTALL "$ENV{HOME}/ops-mlir-work/install/ops" CACHE PATH "installed OPS")
set(OPS_SRC "$ENV{HOME}/ops-mlir-work/OPS" CACHE PATH "OPS source tree (apps/c)")
set(OPSJIT_BUILD "$ENV{HOME}/ops-mlir-work/build/ops-mlir" CACHE PATH "ops-mlir build tree")
set(TGV_ROOT "$ENV{HOME}/ops-mlir-work/reguly-tests/apps/TGV_mixed" CACHE PATH "TGV_mixed (github.com/reguly/tests)")
option(OPS_TEST "Register the apps' tests with ctest" ON)
option(OPSJIT_APPS_CUDA "Build the CUDA variants" OFF)
option(OPSJIT_APPS_HIP "Build the HIP variants (AMD GPUs; needs an OPS installed with OPS_HIP=ON, platform amd, and ROCm)" OFF)
set(OPSJIT_HIP_ARCH "gfx90a" CACHE STRING "AMD GPU architecture(s) of the HIP variants (gfx90a: MI250X)")
option(OPSJIT_APPS_FORTRAN "Build the Fortran applications (needs flang and OPS's f2c library)" OFF)
set(OPSJIT_APPS "" CACHE STRING "build only these applications (semicolon separated names as in this file); empty: all")

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# project() has already created an empty CMAKE_BUILD_TYPE cache entry, which a plain `set(... CACHE)` does not override: without FORCE the
# applications (and the stock AOT code of the baselines) were compiled without optimisation.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_C_FLAGS_RELEASE "-O3 -g")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -g")

find_package(OpenMP REQUIRED)
find_package(MPI)
find_package(HDF5 COMPONENTS C HL)
if(OPSJIT_APPS_FORTRAN)
  enable_language(Fortran)
  set(OPS_FORTRAN_F2C_LIB "${OPS_SRC}/ops/fortran/lib/clang/libops_f2c_seq.a" CACHE FILEPATH "OPS's f2c library")
  set(OPS_FORTRAN_MOD_DIR "${OPS_SRC}/ops/fortran/mod/clang" CACHE PATH "OPS's Fortran .mod files (f2c)")
endif()
if(OPSJIT_APPS_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
endif()
if(OPSJIT_APPS_HIP)
  # The HIP source of an application (the translator's hip/hip_kernels.cpp, through a generated .hip file) is compiled as the CMake
  # HIP language by ROCm's own clang: the ROCm headers do not work with upstream clang (they use macros and declarations of AMD's
  # fork). Everything else stays on the pinned compiler and its OpenMP runtime, and the executables are linked by it with
  # libamdhip64.
  if(NOT ROCM_PATH)
    if(DEFINED ENV{ROCM_PATH})
      set(ROCM_PATH "$ENV{ROCM_PATH}")
    else()
      set(ROCM_PATH /opt/rocm)
    endif()
  endif()
  set(ROCM_PATH "${ROCM_PATH}" CACHE PATH "ROCm installation (OPSJIT_APPS_HIP)")
  if(NOT EXISTS "${ROCM_PATH}/include/hip/hip_runtime.h" OR NOT EXISTS "${ROCM_PATH}/lib/libamdhip64.so")
    message(FATAL_ERROR "OPSJIT_APPS_HIP: no HIP in ROCM_PATH=${ROCM_PATH} (include/hip/hip_runtime.h, lib/libamdhip64.so): -DROCM_PATH=<ROCm>")
  endif()
  if(CMAKE_VERSION VERSION_LESS 3.21)
    message(FATAL_ERROR "OPSJIT_APPS_HIP needs CMake 3.21 (the HIP language)")
  endif()
  if(NOT CMAKE_HIP_COMPILER)
    set(CMAKE_HIP_COMPILER "${ROCM_PATH}/llvm/bin/clang++")
  endif()
  set(CMAKE_HIP_ARCHITECTURES "${OPSJIT_HIP_ARCH}")
  enable_language(HIP)
  # AMD's clang contracts a*b+c into fused multiply-adds by default (-ffp-contract=fast), the JIT's code is not: like --fmad=false
  # for the CUDA variants, so that verify mode and the AOT baselines compare the same arithmetic (TeaLeaf's reductions of
  # nearly cancelling terms differed by up to 1e-5 otherwise).
  set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -ffp-contract=off")
  set(OPSJIT_HIP_LIBS "${ROCM_PATH}/lib/libamdhip64.so" "-Wl,-rpath,${ROCM_PATH}/lib")
endif()
# After the packages above: OPSConfig only imports the backends whose dependencies were found.
find_package(OPS REQUIRED HINTS "${OPS_INSTALL}/lib/cmake")

set(OPS_TRANSLATOR "${OPS_INSTALL}/translator/ops_translator/ops-translator")
set(OPS_PYTHON "${OPS_INSTALL}/translator/ops_translator/ops_venv/bin/python3")
set(OPSJIT_IMPORTER "${OPSJIT_BUILD}/bin/ops-kernel-import")
foreach(f OPS_TRANSLATOR OPS_PYTHON OPSJIT_IMPORTER)
  if(NOT EXISTS "${${f}}")
    message(FATAL_ERROR "${f}: ${${f}} does not exist")
  endif()
endforeach()

add_library(opsjit SHARED IMPORTED)
set_target_properties(opsjit PROPERTIES IMPORTED_LOCATION "${OPSJIT_BUILD}/lib/libopsjit.so"
                      INTERFACE_LINK_OPTIONS "-Wl,-rpath,${OPSJIT_BUILD}/lib")

enable_testing()
include("${CMAKE_CURRENT_SOURCE_DIR}/../cmake/OpsApps.cmake")

set(c_apps "${OPS_SRC}/apps/c")

macro(ops_app name dir)
  if(OPSJIT_APPS AND NOT "${name}" IN_LIST OPSJIT_APPS)
    # not selected
  elseif(EXISTS "${dir}")
    ops_jit_add_app(${name} SOURCE_DIR "${dir}" TEST_SCRIPT "${dir}/cmake_test.sh" ${ARGN})
  else()
    message(WARNING "${dir} does not exist: ${name} skipped")
  endif()
endmacro()

ops_app(laplace2d "${c_apps}/laplace2d_tutorial/step7")
ops_app(poisson "${c_apps}/poisson")
ops_app(lazy_triggers "${c_apps}/lazy_triggers")
ops_app(clover_leaf "${c_apps}/CloverLeaf"
        INPUT_COPY clover_bm_short.in clover.in NO_SEQ_TEST AOT_BASELINE ODD profile OTHERS start.cpp time_step.cpp build_field.cpp read_input.cpp initialise.cpp advection.cpp)
ops_app(clover_leaf_3D "${c_apps}/CloverLeaf_3D"
        NO_SEQ_TEST AOT_BASELINE ODD profile OTHERS start.cpp time_step.cpp build_field.cpp read_input.cpp initialise.cpp advection.cpp)
ops_app(tea_leaf "${c_apps}/TeaLeaf"
        OTHERS build_field.cpp diffuse.cpp initialise.cpp read_input.cpp tea_solve.cpp timestep.cpp)
# mblock and multiDim use the legacy header (ops_seq.h with per-loop globals xdim0...): OPS itself does not build them
# (apps/c/CMakeLists.txt), so they are not built here either. lowdim needs HDF5, like in OPS.
if(HDF5_FOUND AND TARGET OPS::ops_hdf5_seq)
  ops_app(lowdim "${c_apps}/lowdim_test" HDF5)
endif()

# TGV (OpenSBLI), double, single and mixed precision. tgv_<p>: the benchmark as it is (for the performance runs);
# tgvs_<p>: 33^3 points and 3 steps, run in verify mode by ctest (the application prints no QA value).
if(HDF5_FOUND AND TARGET OPS::ops_hdf5_seq)
  # Include flags of the kernel importer: one -I per directory (a wrapper such as h5pcc reports several, and `-I${list}` would turn the
  # second into an input file for clang), and MPI's (a parallel hdf5.h includes mpi.h, which is not on the default search path of a
  # module-provided MPI).
  set(OPSJIT_IMPORTER_INCLUDES "")
  foreach(_dir IN LISTS HDF5_INCLUDE_DIRS MPI_CXX_INCLUDE_DIRS)
    list(APPEND OPSJIT_IMPORTER_INCLUDES "-I${_dir}")
  endforeach()
  list(REMOVE_DUPLICATES OPSJIT_IMPORTER_INCLUDES)
  foreach(variant DP SP SPDP HP HPSP)
    if(EXISTS "${TGV_ROOT}/TGsym_${variant}")
      if(NOT OPSJIT_APPS OR tgv_${variant} IN_LIST OPSJIT_APPS)
      ops_jit_add_app(tgv_${variant} SOURCE_DIR "${TGV_ROOT}/TGsym_${variant}" HDF5 AOT_BASELINE
                      IMPORTER_FLAGS ${OPSJIT_IMPORTER_INCLUDES})
      endif()
      if(NOT OPSJIT_APPS OR tgvs_${variant} IN_LIST OPSJIT_APPS)
      ops_jit_add_app(tgvs_${variant} SOURCE_DIR "${TGV_ROOT}/TGsym_${variant}" HDF5 VERIFY_ONLY
                      IMPORTER_FLAGS ${OPSJIT_IMPORTER_INCLUDES}
                      PATCH_FILE opensbli.cpp
                      PATCH "block0np0 = mult\\*512\\+1" "block0np0 = mult*32+1"
                            "block0np1 = 513" "block0np1 = 33"
                            "block0np2 = 513" "block0np2 = 33"
                            "niter = 20" "niter = 3")
      endif()
    endif()
  endforeach()
else()
  message(STATUS "HDF5 or OPS::ops_hdf5_seq not found: TGV_mixed skipped")
endif()

# Fortran applications (f2c targets of OPS): kernels imported by provider F. multiDim, shsgc and lowdim_test use OPS's
# Fortran HDF5 module and are not built.
if(OPSJIT_APPS_FORTRAN)
  include("${CMAKE_CURRENT_SOURCE_DIR}/../cmake/OpsFortranApps.cmake")
  set(f_apps "${OPS_SRC}/apps/fortran")
  macro(ops_fortran_app name dir)
    if(OPSJIT_APPS AND NOT "${name}" IN_LIST OPSJIT_APPS)
      # not selected
    elseif(EXISTS "${dir}")
      ops_jit_add_fortran_app(${name} SOURCE_DIR "${dir}" ${ARGN})
    else()
      message(WARNING "${dir} does not exist: ${name} skipped")
    endif()
  endmacro()
  ops_fortran_app(laplace2d_ftn "${f_apps}/laplace2d_tutorial/step7" MAIN laplace2d.F90 MODULES constants.F90)
  ops_fortran_app(poisson_ftn "${f_apps}/poisson" MAIN poisson.F90 MODULES constants.F90)
endif()
