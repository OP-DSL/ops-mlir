// ops-eliminate-dead-writes: stores of temporaries that a fused kernel produces and consumes.
// RUN: ops-opt %s -ops-fuse-point-local=max-loops=2 -ops-forward-stores -ops-eliminate-dead-writes | FileCheck %s --check-prefix=SAFE
// RUN: ops-opt %s -ops-fuse-point-local=max-loops=2 -ops-forward-stores -ops-eliminate-dead-writes=mode=unsafe | FileCheck %s --check-prefix=UNSAFE
// RUN: ops-opt %s -ops-fuse-point-local=max-loops=2 -ops-forward-stores -ops-eliminate-dead-writes=mode=off | FileCheck %s --check-prefix=OFF

// t = 2a; b = t + 1 (fused, t forwarded); later t = a (write-only, full range): the first store of t is dead.
// SAFE-LABEL: ops.chain @killed
// SAFE: ops.par_loop
// SAFE-SAME: %arg1 : !ops.dat<f64, 2, 1> read
// SAFE-NOT: ops.write %{{[a-z0-9]+}}[0, 0], %{{[a-z0-9]+}} : !ops.acc<f64, 2, 1>{{$}}
// SAFE: ops.dead_dats = array<i64: 1>
// SAFE: ops.par_loop
// SAFE: ops.write
// UNSAFE-LABEL: ops.chain @killed
// UNSAFE: ops.dead_dats = array<i64: 1>
// UNSAFE-NOT: ops.unsafe_dead_dats
// OFF-LABEL: ops.chain @killed
// OFF-NOT: ops.dead_dats
ops.chain @killed(%a: !ops.dat<f64, 2, 1>, %t: !ops.dat<f64, 2, 1>, %b: !ops.dat<f64, 2, 1>,
                  %lo0: index, %hi0: index, %lo1: index, %hi1: index,
                  %lo2: index, %hi2: index, %lo3: index, %hi3: index,
                  %lo4: index, %hi4: index, %lo5: index, %hi5: index)
    attributes {"ops.range_values" = [array<i64: 0, 8, 0, 8>, array<i64: 0, 8, 0, 8>, array<i64: 0, 8, 0, 8>]} {
  ops.par_loop range(%lo0, %hi0, %lo1, %hi1)
      dats(%a : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %t : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %v = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    %two = arith.constant 2.0 : f64
    %w = arith.mulf %v, %two : f64
    ops.write %y[0, 0], %w : !ops.acc<f64, 2, 1>
  }
  ops.par_loop range(%lo2, %hi2, %lo3, %hi3)
      dats(%t : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %b : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %v = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    %one = arith.constant 1.0 : f64
    %w = arith.addf %v, %one : f64
    ops.write %y[0, 0], %w : !ops.acc<f64, 2, 1>
  }
  ops.par_loop range(%lo4, %hi4, %lo5, %hi5)
      dats(%a : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %t : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %v = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    ops.write %y[0, 0], %v : !ops.acc<f64, 2, 1>
  }
  ops.return
}

// Same, but nothing overwrites t afterwards: safe keeps the store, unsafe drops it (t was consumed inside the kernel);
// b, the result of the chain, is kept in both modes.
// SAFE-LABEL: ops.chain @end_of_chain
// SAFE-NOT: ops.dead_dats
// SAFE: ops.return
// UNSAFE-LABEL: ops.chain @end_of_chain
// UNSAFE: ops.dead_dats = array<i64: 1>,
// UNSAFE: ops.unsafe_dead_dats = array<i64: 1>
ops.chain @end_of_chain(%a: !ops.dat<f64, 2, 1>, %t: !ops.dat<f64, 2, 1>, %b: !ops.dat<f64, 2, 1>,
                        %lo0: index, %hi0: index, %lo1: index, %hi1: index,
                        %lo2: index, %hi2: index, %lo3: index, %hi3: index)
    attributes {"ops.range_values" = [array<i64: 0, 8, 0, 8>, array<i64: 0, 8, 0, 8>]} {
  ops.par_loop range(%lo0, %hi0, %lo1, %hi1)
      dats(%a : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %t : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %v = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    ops.write %y[0, 0], %v : !ops.acc<f64, 2, 1>
  }
  ops.par_loop range(%lo2, %hi2, %lo3, %hi3)
      dats(%t : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %b : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %v = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    ops.write %y[0, 0], %v : !ops.acc<f64, 2, 1>
  }
  ops.return
}

// A later loop reads t across points (not fused): the store is live in both modes.
// SAFE-LABEL: ops.chain @read_later
// SAFE-NOT: ops.dead_dats
// SAFE: ops.return
// UNSAFE-LABEL: ops.chain @read_later
// UNSAFE-NOT: ops.dead_dats
// UNSAFE: ops.return
ops.chain @read_later(%a: !ops.dat<f64, 2, 1>, %t: !ops.dat<f64, 2, 1>, %b: !ops.dat<f64, 2, 1>,
                      %lo0: index, %hi0: index, %lo1: index, %hi1: index,
                      %lo2: index, %hi2: index, %lo3: index, %hi3: index)
    attributes {"ops.range_values" = [array<i64: 0, 8, 0, 8>, array<i64: 1, 7, 1, 7>]} {
  ops.par_loop range(%lo0, %hi0, %lo1, %hi1)
      dats(%a : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %t : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %v = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    ops.write %y[0, 0], %v : !ops.acc<f64, 2, 1>
  }
  ops.par_loop range(%lo2, %hi2, %lo3, %hi3)
      dats(%t : !ops.dat<f64, 2, 1> read #ops.stencil<[[1, 0], [-1, 0]]>, %b : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %u = ops.read %x[1, 0] : !ops.acc<f64, 2, 1> -> f64
    %v = ops.read %x[-1, 0] : !ops.acc<f64, 2, 1> -> f64
    %w = arith.addf %u, %v : f64
    ops.write %y[0, 0], %w : !ops.acc<f64, 2, 1>
  }
  ops.return
}

// A loop whose every store is dead is removed, and the chain's ops.range_values with it (the later loops keep theirs).
// RUN: ops-opt %s -ops-eliminate-dead-writes | FileCheck %s --check-prefix=ERASE
// ERASE-LABEL: ops.chain @erased
// ERASE-SAME: ops.range_values = [array<i64: 0, 8, 0, 4>, array<i64: 0, 8, 0, 8>]
// ERASE-COUNT-2: ops.par_loop
// ERASE-NOT: ops.par_loop
ops.chain @erased(%a: !ops.dat<f64, 2, 1>, %t: !ops.dat<f64, 2, 1>, %b: !ops.dat<f64, 2, 1>,
                  %lo0: index, %hi0: index, %lo1: index, %hi1: index,
                  %lo2: index, %hi2: index, %lo3: index, %hi3: index,
                  %lo4: index, %hi4: index, %lo5: index, %hi5: index)
    attributes {"ops.range_values" = [array<i64: 0, 8, 0, 8>, array<i64: 0, 8, 0, 4>, array<i64: 0, 8, 0, 8>]} {
  ops.par_loop range(%lo0, %hi0, %lo1, %hi1)
      dats(%a : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %t : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %v = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    ops.write %y[0, 0], %v : !ops.acc<f64, 2, 1>
  }
  ops.par_loop range(%lo2, %hi2, %lo3, %hi3)
      dats(%a : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %b : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %v = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    ops.write %y[0, 0], %v : !ops.acc<f64, 2, 1>
  }
  ops.par_loop range(%lo4, %hi4, %lo5, %hi5)
      dats(%a : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %t : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars() {
  ^bb0(%x: !ops.acc<f64, 2, 1>, %y: !ops.acc<f64, 2, 1>):
    %v = ops.read %x[0, 0] : !ops.acc<f64, 2, 1> -> f64
    ops.write %y[0, 0], %v : !ops.acc<f64, 2, 1>
  }
  ops.return
}
