// ops-fuse-point-local cost-model=<machine>: a join that every rule allows is only taken where the fusion cost model
// predicts the joined kernel faster than the two apart (by cost-model-margin).
// RUN: ops-opt %s -ops-fuse-point-local=cost-model=mi250x | FileCheck %s
// RUN: ops-opt %s -ops-fuse-point-local=cost-model=a100 | FileCheck %s
// RUN: ops-opt %s -ops-fuse-point-local=cost-model=h100 | FileCheck %s
// RUN: ops-opt %s -ops-fuse-point-local=cost-model=mi300a | FileCheck %s
// RUN: ops-opt %s -ops-fuse-point-local | FileCheck %s --check-prefix=NOMODEL
// RUN: not ops-opt %s -ops-fuse-point-local=cost-model=v100 2>&1 | FileCheck %s --check-prefix=UNKNOWN

// UNKNOWN: unknown cost model 'v100' (a100, h100, mi250x or mi300a)

// b = 2a, then c = b + 1 over 4096^2 points: fused, b is forwarded (3 of the 4 streams of DRAM traffic remain). Joined.
// CHECK-LABEL: ops.chain @producer_consumer
// CHECK: ops.par_loop
// CHECK-SAME: ops.fused_loops
// CHECK-NOT: ops.par_loop
// NOMODEL-LABEL: ops.chain @producer_consumer
// NOMODEL: ops.fused_loops
ops.chain @producer_consumer(%a: !ops.dat<f64, 2, 1>, %b: !ops.dat<f64, 2, 1>, %c: !ops.dat<f64, 2, 1>,
                             %lo: index, %hi: index)
    attributes {"ops.range_values" = [array<i64: 0, 4096, 0, 4096>, array<i64: 0, 4096, 0, 4096>]} {
  ops.par_loop range(%lo, %hi, %lo, %hi)
      dats(%a : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %b : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %v = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    %two = arith.constant 2.0 : f64
    %w = arith.mulf %v, %two : f64
    ops.write %y[0, 0], %w : !ops.acc<f64, 2, 1>
  }
  ops.par_loop range(%lo, %hi, %lo, %hi)
      dats(%b : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %c : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %v = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    %one = arith.constant 1.0 : f64
    %w = arith.addf %v, %one : f64
    ops.write %y[0, 0], %w : !ops.acc<f64, 2, 1>
  }
  ops.return
}

// b = 2a and d = 3c share nothing: fused, the same bytes move and only a launch is saved, far below the margin. Kept
// apart (without the model the planner joins independent loops).
// CHECK-LABEL: ops.chain @unrelated
// CHECK-NOT: ops.fused_loops
// CHECK: ops.par_loop
// CHECK: ops.par_loop
// CHECK: ops.return
// NOMODEL-LABEL: ops.chain @unrelated
// NOMODEL: ops.fused_loops
ops.chain @unrelated(%a: !ops.dat<f64, 2, 1>, %b: !ops.dat<f64, 2, 1>, %c: !ops.dat<f64, 2, 1>, %d: !ops.dat<f64, 2, 1>,
                     %lo: index, %hi: index)
    attributes {"ops.range_values" = [array<i64: 0, 4096, 0, 4096>, array<i64: 0, 4096, 0, 4096>]} {
  ops.par_loop range(%lo, %hi, %lo, %hi)
      dats(%a : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %b : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %v = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    %two = arith.constant 2.0 : f64
    %w = arith.mulf %v, %two : f64
    ops.write %y[0, 0], %w : !ops.acc<f64, 2, 1>
  }
  ops.par_loop range(%lo, %hi, %lo, %hi)
      dats(%c : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %d : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %v = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    %three = arith.constant 3.0 : f64
    %w = arith.mulf %v, %three : f64
    ops.write %y[0, 0], %w : !ops.acc<f64, 2, 1>
  }
  ops.return
}
