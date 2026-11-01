// A guarded group (ops-fuse-point-local guarded=true) executed with mlir-runner: the loop runs over the bounding box,
// the member under ops.point_in only at the points of its own range. CPU pipeline, sequential, OpenMP, specialised ranges.
// RUN: ops-opt %s -ops-jit-cpu="omp=false" \
// RUN:   | mlir-runner -e main -entry-point-result=void -shared-libs=%mlir_runner_utils,%mlir_c_runner_utils \
// RUN:   | FileCheck %s
// RUN: ops-opt %s -ops-jit-cpu="omp=true" \
// RUN:   | mlir-runner -e main -entry-point-result=void -shared-libs=%mlir_runner_utils,%mlir_c_runner_utils,%mlir_omp \
// RUN:   | FileCheck %s
// RUN: ops-opt %s -ops-jit-cpu="omp=false specialize=ranges" \
// RUN:   | mlir-runner -e main -entry-point-result=void -shared-libs=%mlir_runner_utils,%mlir_c_runner_utils \
// RUN:   | FileCheck %s

// Box [1,5) x [1,5). Member 1 (rows 2..3 only): v = 1. Member 2 (whole box): w = u + v.
ops.chain @guarded_group(%lo0: index, %hi0: index, %lo1: index, %hi1: index, %u: !ops.dat<f64, 2, 1>,
                         %v: !ops.dat<f64, 2, 1>, %w: !ops.dat<f64, 2, 1>, %mlo0: index, %mhi0: index, %mlo1: index,
                         %mhi1: index) attributes {ops.func_name = "guarded", ops.range_values = [array<i64: 1, 5, 1, 5>]} {
  ops.par_loop range(%lo0, %hi0, %lo1, %hi1)
      dats(%u : !ops.dat<f64, 2, 1> read #ops.stencil<[[0, 0]]>, %v : !ops.dat<f64, 2, 1> rw #ops.stencil<[[0, 0]]>,
           %w : !ops.dat<f64, 2, 1> write #ops.stencil<[[0, 0]]>)
      scalars(%mlo0, %mhi0, %mlo1, %mhi1 : index, index, index, index) {
  ^bb0(%a: !ops.acc<f64, 2, 1>, %b: !ops.acc<f64, 2, 1>, %c: !ops.acc<f64, 2, 1>, %l0: index, %h0: index, %l1: index, %h1: index):
    %in = ops.point_in %l0, %h0, %l1, %h1
    scf.if %in {
      %one = arith.constant 1.0 : f64
      ops.write %b[0, 0], %one : !ops.acc<f64, 2, 1>
    }
    %x = ops.read %a[0, 0] : !ops.acc<f64, 2, 1> -> f64
    %y = ops.read %b[0, 0] : !ops.acc<f64, 2, 1> -> f64
    %s = arith.addf %x, %y : f64
    ops.write %c[0, 0], %s : !ops.acc<f64, 2, 1>
  }
  ops.return
}

func.func private @guarded(memref<?x?xf64, strided<[?, 1], offset: ?>>, memref<?x?xf64, strided<[?, 1], offset: ?>>,
                           memref<?x?xf64, strided<[?, 1], offset: ?>>, index, index, index, index, index, index,
                           index, index, index, index, index, index, index, index, index, index)
func.func private @printMemrefF64(memref<*xf64>)

func.func @fill(%m: memref<6x6xf64>, %value: f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c6 = arith.constant 6 : index
  scf.for %j = %c0 to %c6 step %c1 {
    scf.for %i = %c0 to %c6 step %c1 {
      memref.store %value, %m[%j, %i] : memref<6x6xf64>
    }
  }
  return
}

func.func @main() {
  %zero = arith.constant 0.0 : f64
  %ten = arith.constant 10.0 : f64
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c5 = arith.constant 5 : index
  %u = memref.alloc() : memref<6x6xf64>
  %v = memref.alloc() : memref<6x6xf64>
  %w = memref.alloc() : memref<6x6xf64>
  call @fill(%u, %ten) : (memref<6x6xf64>, f64) -> ()
  call @fill(%v, %zero) : (memref<6x6xf64>, f64) -> ()
  call @fill(%w, %zero) : (memref<6x6xf64>, f64) -> ()
  %ud = memref.cast %u : memref<6x6xf64> to memref<?x?xf64, strided<[?, 1], offset: ?>>
  %vd = memref.cast %v : memref<6x6xf64> to memref<?x?xf64, strided<[?, 1], offset: ?>>
  %wd = memref.cast %w : memref<6x6xf64> to memref<?x?xf64, strided<[?, 1], offset: ?>>
  // Box x in [1,5), y in [1,5); the guarded member: x in [1,5), y in [2,4).
  call @guarded(%ud, %vd, %wd, %c0, %c0, %c0, %c0, %c0, %c0, %c1, %c5, %c1, %c5, %c0, %c0, %c1, %c5, %c2, %c4)
      : (memref<?x?xf64, strided<[?, 1], offset: ?>>, memref<?x?xf64, strided<[?, 1], offset: ?>>,
         memref<?x?xf64, strided<[?, 1], offset: ?>>, index, index, index, index, index, index, index, index, index, index,
         index, index, index, index, index, index) -> ()
  %vu = memref.cast %v : memref<6x6xf64> to memref<*xf64>
  call @printMemrefF64(%vu) : (memref<*xf64>) -> ()
  // CHECK: [0, 0, 0, 0, 0, 0],
  // CHECK-NEXT: [0, 0, 0, 0, 0, 0],
  // CHECK-NEXT: [0, 1, 1, 1, 1, 0],
  // CHECK-NEXT: [0, 1, 1, 1, 1, 0],
  // CHECK-NEXT: [0, 0, 0, 0, 0, 0],
  // CHECK-NEXT: [0, 0, 0, 0, 0, 0]]
  %wu = memref.cast %w : memref<6x6xf64> to memref<*xf64>
  call @printMemrefF64(%wu) : (memref<*xf64>) -> ()
  // CHECK: [0, 0, 0, 0, 0, 0],
  // CHECK-NEXT: [0, 10, 10, 10, 10, 0],
  // CHECK-NEXT: [0, 11, 11, 11, 11, 0],
  // CHECK-NEXT: [0, 11, 11, 11, 11, 0],
  // CHECK-NEXT: [0, 10, 10, 10, 10, 0],
  // CHECK-NEXT: [0, 0, 0, 0, 0, 0]]
  return
}
