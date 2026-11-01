// ops-fuse-point-local guarded=true: loops of different ranges share a kernel over their bounding box.
// RUN: ops-opt %s -ops-fuse-point-local=guarded=true | FileCheck %s
// RUN: ops-opt %s -ops-fuse-point-local | FileCheck %s --check-prefix=NOGUARD
// RUN: ops-opt %s -ops-fuse-point-local=guarded=true | ops-opt | FileCheck %s

// b = 2a over the interior [1,7) x [0,8), then c = b + a over [0,8) x [0,8). Point-local: one guarded kernel over
// [0,8) x [0,8); the first member runs under ops.point_in of its own range.
// CHECK-LABEL: ops.chain @interior_then_full
// CHECK-SAME: ops.range_values = [array<i64: 0, 8, 0, 8>]
// CHECK-DAG: [[LO0:%.+]] = arith.minsi %arg3, %arg7 : index
// CHECK-DAG: [[HI0:%.+]] = arith.maxsi %arg4, %arg8 : index
// CHECK-DAG: [[LO1:%.+]] = arith.minsi %arg5, %arg9 : index
// CHECK-DAG: [[HI1:%.+]] = arith.maxsi %arg6, %arg10 : index
// CHECK: ops.par_loop range([[LO0]], [[HI0]], [[LO1]], [[HI1]])
// CHECK-SAME: scalars(%arg3, %arg4, %arg5, %arg6 : index, index, index, index)
// CHECK-SAME: ops.fused_loops
// CHECK: ^bb0({{.*}}, [[L0:%[a-z0-9]+]]: index, [[H0:%[a-z0-9]+]]: index, [[L1:%[a-z0-9]+]]: index, [[H1:%[a-z0-9]+]]: index):
// CHECK: [[IN:%.+]] = ops.point_in [[L0]], [[H0]], [[L1]], [[H1]]
// CHECK: scf.if [[IN]] {
// CHECK: ops.write
// CHECK: }
// CHECK: ops.read
// CHECK: ops.write
// CHECK-NOT: ops.par_loop
//
// NOGUARD-LABEL: ops.chain @interior_then_full
// NOGUARD: ops.par_loop
// NOGUARD: ops.par_loop
// NOGUARD-NOT: ops.point_in
ops.chain @interior_then_full(%a: !ops.dat<f64, 2, 1>, %b: !ops.dat<f64, 2, 1>, %c: !ops.dat<f64, 2, 1>,
                              %lo0: index, %hi0: index, %lo1: index, %hi1: index,
                              %lo2: index, %hi2: index, %lo3: index, %hi3: index)
    attributes {"ops.range_values" = [array<i64: 1, 7, 0, 8>, array<i64: 0, 8, 0, 8>]} {
  ops.par_loop range(%lo0, %hi0, %lo1, %hi1)
      dats(%a : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %b : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %v = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    %two = arith.constant 2.0 : f64
    %w = arith.mulf %v, %two : f64
    ops.write %y[0, 0], %w : !ops.acc<f64, 2, 1>
  }
  ops.par_loop range(%lo2, %hi2, %lo3, %hi3)
      dats(%a : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %b : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>,
           %c : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>, %z: !ops.acc<f64, 2, 1>):
    %u = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    %v = ops.read %y[0, 0] : !ops.acc<f64, 2, 1> -> f64
    %w = arith.addf %u, %v : f64
    ops.write %z[0, 0], %w : !ops.acc<f64, 2, 1>
  }
  ops.return
}

// A member that reads across points may be smaller than the box: it only runs at its own points (ops.point_in), so it
// reads exactly what it reads unfused. One guarded kernel.
// CHECK-LABEL: ops.chain @stencil_member
// CHECK: ops.par_loop
// CHECK-SAME: ops.fused_loops
// CHECK: ops.write
// CHECK: ops.point_in
// CHECK: scf.if
// CHECK: ops.read %{{.*}} [1, 0]
// CHECK-NOT: ops.par_loop
ops.chain @stencil_member(%a: !ops.dat<f64, 2, 1>, %b: !ops.dat<f64, 2, 1>, %c: !ops.dat<f64, 2, 1>,
                          %lo0: index, %hi0: index, %lo1: index, %hi1: index,
                          %lo2: index, %hi2: index, %lo3: index, %hi3: index)
    attributes {"ops.range_values" = [array<i64: 0, 8, 0, 8>, array<i64: 1, 7, 1, 7>]} {
  ops.par_loop range(%lo0, %hi0, %lo1, %hi1)
      dats(%a : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %b : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %v = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    ops.write %y[0, 0], %v : !ops.acc<f64, 2, 1>
  }
  ops.par_loop range(%lo2, %hi2, %lo3, %hi3)
      dats(%a : !ops.dat<f64, 2, 1> read #ops.stencil<[[1, 0], [-1, 0]]>, %c : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %z: !ops.acc<f64, 2, 1>):
    %u = ops.read %x[1, 0] : !ops.acc<f64, 2, 1> -> f64
    %v = ops.read %x[-1, 0] : !ops.acc<f64, 2, 1> -> f64
    %w = arith.addf %u, %v : f64
    ops.write %z[0, 0], %w : !ops.acc<f64, 2, 1>
  }
  ops.return
}
