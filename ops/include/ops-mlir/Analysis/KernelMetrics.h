//===- KernelMetrics.h - static measures of a loop body for performance models -*- C++ -*-===//
//
// What a performance model needs to know about one ops.par_loop (an unfused loop or a fused group, after the plan
// passes), computed from the IR alone: the iteration space; per dat operand the element size, components, access,
// stencil shape (points, radius per dimension, data-dependent or strided reads); the memory operations (loads, distinct
// loads, stores); the arithmetic by class (add, multiply, divide, square root, transcendental, compare/select, integer,
// conversions); control flow; and the largest number of values live at once (a proxy for registers).
//
//===----------------------------------------------------------------------===//

#ifndef OPS_MLIR_ANALYSIS_KERNELMETRICS_H
#define OPS_MLIR_ANALYSIS_KERNELMETRICS_H

#include "ops-mlir/Dialect/OPS/IR/OPSOps.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ops_mlir::ops {

struct DatMetrics {
  int64_t elemBytes = 0; ///< bytes of one component
  int64_t ncomp = 1;
  bool reads = false, writes = false;
  bool dynamic = false;   ///< read at data-dependent offsets
  bool unbounded = false; ///< a stencil stride other than 1 (reads along whole lines)
  int64_t readPoints = 0; ///< distinct offsets read (all components)
  int64_t writePoints = 0;
  int64_t loads = 0, stores = 0;       ///< memory operations in the body
  llvm::SmallVector<int64_t, 3> radLo, radHi; ///< smallest / largest offset read, per dimension (OPS order)
  unsigned operand = 0; ///< the loop's first operand on this dat (its index in ParLoopOp::getDats())
};

struct KernelMetrics {
  unsigned rank = 0;
  llvm::SmallVector<int64_t, 6> range; ///< [lo0, hi0, ...]
  double points = 0;                    ///< iterations
  std::vector<DatMetrics> dats;         ///< per distinct dat operand
  int64_t loads = 0, distinctLoads = 0, dynLoads = 0, stores = 0;
  int64_t fadd = 0, fmul = 0, fdiv = 0, fsqrt = 0, ftrans = 0, fcmp = 0, select = 0, intOps = 0, casts = 0;
  int64_t ifs = 0, maxDepth = 0, opsInIf = 0;
  int64_t maxLive = 0;      ///< values live at once (not counting constants)
  int64_t maxLiveWords = 0; ///< the same in 32-bit words (64-bit values count twice)
  /// The same with every load issued at the start of the body (what a GPU compiler does to hide memory latency, as far as
  /// registers allow): an upper estimate of the registers the data need.
  int64_t maxLiveHoisted = 0, maxLiveHoistedWords = 0;
  int64_t reductions = 0, scalars = 0, ops = 0;
  bool f64 = false;         ///< any double precision arithmetic

  /// One JSON object (no trailing newline).
  std::string toJson() const;
};

/// The measures of `loop` over the concrete `range` ([lo0, hi0, ...]); the body must be materialised.
KernelMetrics computeKernelMetrics(ParLoopOp loop, llvm::ArrayRef<int64_t> range);

} // namespace ops_mlir::ops

#endif // OPS_MLIR_ANALYSIS_KERNELMETRICS_H
