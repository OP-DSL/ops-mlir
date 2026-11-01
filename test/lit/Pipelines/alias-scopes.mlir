// The accesses through the dat pointers of a lowered group carry scoped alias metadata (ops-mark-noalias), also inside
// the OpenMP region whose body LLVM outlines (where the `noalias` of the arguments does not reach).
// RUN: ops-opt %s -ops-jit-cpu="omp=true" | FileCheck %s

// CHECK: llvm.func @scaled
// CHECK: omp.parallel
// CHECK: llvm.load {{.*}} {alias_scopes = [#[[A:[a-z0-9_]+]]], {{.*}}noalias_scopes = [#[[B:[a-z0-9_]+]]]
// CHECK: llvm.store {{.*}} {alias_scopes = [#[[B]]], {{.*}}noalias_scopes = [#[[A]]]
ops.chain @scaled_group(%lo0: index, %hi0: index, %lo1: index, %hi1: index, %u: !ops.dat<f64, 2, 1>,
                        %v: !ops.dat<f64, 2, 1>) attributes {ops.func_name = "scaled", ops.range_values = [array<i64: 0, 8, 0, 8>]} {
  ops.par_loop range(%lo0, %hi0, %lo1, %hi1)
      dats(%u : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %v : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>) scalars() {
  ^bb0(%a: !ops.acc<f64, 2, 1>, %b: !ops.acc<f64, 2, 1>):
    %x = ops.read %a[0, 0] : !ops.acc<f64, 2, 1> -> f64
    %y = arith.addf %x, %x : f64
    ops.write %b[0, 0], %y : !ops.acc<f64, 2, 1>
  }
  ops.return
}
