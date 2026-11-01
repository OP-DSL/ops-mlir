// convert-ops-to-scf target=gpu index32=true: the kernel addresses each dat through a flat view with 32-bit arithmetic
// (offset + sum of (shift + coordinate + stencil offset) x stride, no signed wrap), sign-extended to an index once.
// RUN: ops-opt %s -convert-ops-to-scf="target=gpu block=32,4,1 index32=true" | FileCheck %s
// RUN: ops-opt %s -convert-ops-to-scf="target=gpu block=32,4,1" | FileCheck %s --check-prefix=I64

// CHECK-LABEL: func.func @stencil(
// CHECK: gpu.launch
// CHECK: memref.extract_strided_metadata
// CHECK: memref.reinterpret_cast {{.*}} to memref<?xf64>
// CHECK: scf.if
// CHECK: arith.addi {{.*}} overflow<nsw> : i32
// CHECK: arith.muli {{.*}} overflow<nsw> : i32
// CHECK: arith.index_cast {{.*}} : i32 to index
// CHECK: memref.load {{.*}} : memref<?xf64>
// CHECK: memref.store {{.*}} : memref<?xf64>
// I64-LABEL: func.func @stencil(
// I64-NOT: memref.reinterpret_cast
// I64: memref.load {{.*}} : memref<?x?xf64, strided<[?, 1], offset: ?>>
ops.chain @stencil_group(%lo0: index, %hi0: index, %lo1: index, %hi1: index, %u: !ops.dat<f64, 2, 1>,
                         %v: !ops.dat<f64, 2, 1>) attributes {ops.func_name = "stencil", ops.range_values = [array<i64: 1, 4, 1, 4>]} {
  ops.par_loop range(%lo0, %hi0, %lo1, %hi1)
      dats(%u : !ops.dat<f64, 2, 1> read #ops.stencil<[[1, 0], [0, 1]]>,
           %v : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>) scalars() {
  ^bb0(%a: !ops.acc<f64, 2, 1>, %b: !ops.acc<f64, 2, 1>):
    %r = ops.read %a[1, 0] : !ops.acc<f64, 2, 1> -> f64
    %t = ops.read %a[0, 1] : !ops.acc<f64, 2, 1> -> f64
    %s = arith.addf %r, %t : f64
    ops.write %b[0, 0], %s : !ops.acc<f64, 2, 1>
  }
  ops.return
}
