// ops-fuse-point-local recompute=true: a consumer that reads a producer's result across points re-evaluates the
// producer there (xDSL stencil-inlining style), instead of waiting for a separate kernel.
// RUN: ops-opt %s -ops-fuse-point-local="guarded=true box-ratio=4 recompute=true" | FileCheck %s
// RUN: ops-opt %s -ops-fuse-point-local="guarded=true box-ratio=4" | FileCheck %s --check-prefix=NORC
// RUN: ops-opt %s -ops-fuse-point-local="guarded=true box-ratio=4 recompute=true" | ops-opt | FileCheck %s

// t = a * b over x in [-2, 10) (with halo); d = t(x-1) + t(x+1) over the interior [0, 8). Every point the consumer
// reads lies in the producer's range: no guard on the recomputation, only on the consumer (smaller than the box).
// CHECK-LABEL: ops.chain @interior_consumer
// CHECK: ops.par_loop
// CHECK-SAME: %arg0 : !ops.dat<f64, 2, 1> read #ops.stencil<{{\[\[}}0, 0], [-1, 0], [1, 0]]>
// CHECK-SAME: %arg1 : !ops.dat<f64, 2, 1> read #ops.stencil<{{\[\[}}0, 0], [-1, 0], [1, 0]]>
// CHECK-SAME: ops.forwarded = array<i64: 2>
// CHECK: ops.write %{{.*}} [0, 0]
// CHECK: scf.if
// CHECK: ops.read %{{.*}} [-1, 0]
// CHECK: ops.read %{{.*}} [-1, 0]
// CHECK: arith.mulf
// CHECK: ops.read %{{.*}} [1, 0]
// CHECK: ops.read %{{.*}} [1, 0]
// CHECK: arith.mulf
// CHECK-NOT: ops.read
// CHECK: ops.write
// CHECK-NOT: ops.par_loop
// NORC-LABEL: ops.chain @interior_consumer
// NORC: ops.par_loop
// NORC: ops.par_loop
ops.chain @interior_consumer(%a: !ops.dat<f64, 2, 1>, %b: !ops.dat<f64, 2, 1>, %t: !ops.dat<f64, 2, 1>, %d: !ops.dat<f64, 2, 1>,
                             %lo0: index, %hi0: index, %lo1: index, %hi1: index,
                             %lo2: index, %hi2: index, %lo3: index, %hi3: index)
    attributes {"ops.range_values" = [array<i64: -2, 10, 0, 8>, array<i64: 0, 8, 0, 8>]} {
  ops.par_loop range(%lo0, %hi0, %lo1, %hi1)
      dats(%a : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %b : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>,
           %t : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>, %z: !ops.acc<f64, 2, 1>):
    %u = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    %v = ops.read %y[0, 0] : !ops.acc<f64, 2, 1> -> f64
    %w = arith.mulf %u, %v : f64
    ops.write %z[0, 0], %w : !ops.acc<f64, 2, 1>
  }
  ops.par_loop range(%lo2, %hi2, %lo3, %hi3)
      dats(%t : !ops.dat<f64, 2, 1> read #ops.stencil<[[-1, 0], [1, 0]]>, %d : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %l = ops.read %x[-1, 0] : !ops.acc<f64, 2, 1> -> f64
    %r = ops.read %x[1, 0] : !ops.acc<f64, 2, 1> -> f64
    %s = arith.addf %l, %r : f64
    ops.write %y[0, 0], %s : !ops.acc<f64, 2, 1>
  }
  ops.return
}

// The consumer runs over the producer's whole range: at x = 0 and x = 7 the neighbour is outside it, so the
// recomputation is guarded by ops.point_in of the shifted producer range, with the value in memory otherwise.
// CHECK-LABEL: ops.chain @edge_consumer
// CHECK: ops.par_loop
// CHECK: arith.subi
// CHECK: ops.point_in
// CHECK: scf.if %{{.*}} -> (f64)
// CHECK: arith.mulf
// CHECK: scf.yield
// CHECK: } else {
// CHECK: ops.read %{{.*}} [-1, 0]
// CHECK: scf.yield
ops.chain @edge_consumer(%a: !ops.dat<f64, 2, 1>, %b: !ops.dat<f64, 2, 1>, %t: !ops.dat<f64, 2, 1>, %d: !ops.dat<f64, 2, 1>,
                         %lo0: index, %hi0: index, %lo1: index, %hi1: index,
                         %lo2: index, %hi2: index, %lo3: index, %hi3: index)
    attributes {"ops.range_values" = [array<i64: 0, 8, 0, 8>, array<i64: 0, 8, 0, 8>]} {
  ops.par_loop range(%lo0, %hi0, %lo1, %hi1)
      dats(%a : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %b : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>,
           %t : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>, %z: !ops.acc<f64, 2, 1>):
    %u = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    %v = ops.read %y[0, 0] : !ops.acc<f64, 2, 1> -> f64
    %w = arith.mulf %u, %v : f64
    ops.write %z[0, 0], %w : !ops.acc<f64, 2, 1>
  }
  ops.par_loop range(%lo2, %hi2, %lo3, %hi3)
      dats(%t : !ops.dat<f64, 2, 1> read #ops.stencil<[[-1, 0], [1, 0]]>, %d : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %l = ops.read %x[-1, 0] : !ops.acc<f64, 2, 1> -> f64
    %r = ops.read %x[1, 0] : !ops.acc<f64, 2, 1> -> f64
    %s = arith.addf %l, %r : f64
    ops.write %y[0, 0], %s : !ops.acc<f64, 2, 1>
  }
  ops.return
}

// The consumer reads t at a data-dependent offset (ops.read_dyn, e.g. CloverLeaf's upwind `donor`): the read cannot be
// redirected to a recomputation, so the loops stay apart.
// CHECK-LABEL: ops.chain @dynamic_offset
// CHECK: ops.par_loop
// CHECK-NOT: ops.fused_loops
// CHECK: ops.par_loop
// CHECK-NOT: ops.fused_loops
ops.chain @dynamic_offset(%a: !ops.dat<f64, 2, 1>, %b: !ops.dat<f64, 2, 1>, %t: !ops.dat<f64, 2, 1>, %d: !ops.dat<f64, 2, 1>,
                          %lo0: index, %hi0: index, %lo1: index, %hi1: index,
                          %lo2: index, %hi2: index, %lo3: index, %hi3: index)
    attributes {"ops.range_values" = [array<i64: -2, 10, 0, 8>, array<i64: 0, 8, 0, 8>]} {
  ops.par_loop range(%lo0, %hi0, %lo1, %hi1)
      dats(%a : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %b : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>,
           %t : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>, %z: !ops.acc<f64, 2, 1>):
    %u = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    %v = ops.read %y[0, 0] : !ops.acc<f64, 2, 1> -> f64
    %w = arith.mulf %u, %v : f64
    ops.write %z[0, 0], %w : !ops.acc<f64, 2, 1>
  }
  ops.par_loop range(%lo2, %hi2, %lo3, %hi3)
      dats(%t : !ops.dat<f64, 2, 1> read #ops.stencil<[[-1, 0], [1, 0]]>, %d : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %l = ops.read %x[-1, 0] : !ops.acc<f64, 2, 1> -> f64
    %zero = arith.constant 0.0 : f64
    %pos = arith.cmpf ogt, %l, %zero : f64
    %m1 = arith.constant -1 : i32
    %p1 = arith.constant 1 : i32
    %c0 = arith.constant 0 : i32
    %dx = arith.select %pos, %m1, %p1 : i32
    %r = ops.read_dyn %x[%dx, %c0 : i32, i32] : !ops.acc<f64, 2, 1> -> f64
    ops.write %y[0, 0], %r : !ops.acc<f64, 2, 1>
  }
  ops.return
}
