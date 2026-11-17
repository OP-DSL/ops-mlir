//===- FusionCostModel.h - predicted time of a loop or a fused group -*- C++ -*-===//
//
// An analytical model of the time of one GPU kernel from its static measures (KernelMetrics), calibrated per machine on
// the unfused loops of the example applications: DRAM traffic (compulsory bytes, stencil reuse through layer conditions in
// a share of the last-level cache, 32/64-byte sector granularity along x), achieved bandwidth (Little's law with the
// occupancy that the predicted registers allow, less with many concurrent address streams), arithmetic, launch and
// reduction read-back. The measures of a candidate group are composed from its members' (composeMetrics), so the planner can
// ask whether a join pays before building it. See docs/design.md (fusion cost model).
//
//===----------------------------------------------------------------------===//

#ifndef OPS_MLIR_ANALYSIS_FUSIONCOSTMODEL_H
#define OPS_MLIR_ANALYSIS_FUSIONCOSTMODEL_H

#include "ops-mlir/Analysis/KernelMetrics.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <optional>
#include <string>
#include <vector>

namespace ops_mlir::ops {

struct CostModelParams {
  std::string name;
  // Machine (vendor numbers).
  bool amd = false;
  int64_t sms = 0;            ///< SMs (NVIDIA) or CUs (AMD)
  int64_t wave = 32;          ///< lanes of a warp / wavefront
  int64_t regfile = 65536;    ///< NVIDIA: registers per SM
  int64_t maxWarps = 64;      ///< NVIDIA: resident warps per SM
  int64_t maxBlocks = 32;     ///< NVIDIA: resident blocks per SM
  int64_t simds = 4;          ///< AMD: SIMDs per CU
  int64_t vgprs = 512;        ///< AMD: VGPRs per lane per SIMD
  int64_t vgprUnit = 8;       ///< AMD: allocation granularity
  int64_t maxWavesSimd = 8;   ///< AMD: wavefronts per SIMD
  int64_t block = 128;        ///< threads per block of the generated kernels
  int64_t sector = 32;        ///< bytes of the DRAM access granularity
  double l2 = 0, peakBandwidth = 0, flops64 = 0, flops32 = 0;
  // Calibrated.
  double launchUs = 0;        ///< per launch (us)
  double latencyNs = 0;       ///< memory latency in Little's law (ns)
  double efficiency = 1;      ///< achievable share of the peak bandwidth
  double computeFactor = 1;   ///< scales the arithmetic time
  double reductionNs = 0;     ///< per partial value read back and folded
  double streamThreshold = 64, streamSlope = 0, streamFloor = 1; ///< bandwidth with many concurrent streams
  bool pageStreams = false;   ///< count one stream per outermost-dimension offset read (TLB reach), not per cache miss
  double cacheFraction = 0.5; ///< share of the last-level cache that holds stencil layers
  double layerPower = 1;      ///< sharpness of the loss of reuse past the cache (LRU: large)
  double regs[5] = {16, 1, 0, 0, 0}; ///< registers = r0 + r1 live words + r2 dats + r3 distinct loads + r4 ln(1+ops)
};

/// Parameters by name: "a100" (A100 PCIe 40GB), "h100" (H100 PCIe 80GB), "mi250x" (one MI250X GCD), "mi300a" (one MI300A); std::nullopt for an unknown name.
std::optional<CostModelParams> costModelByName(llvm::StringRef name);
/// The parameter set for a device architecture ("sm_80" -> a100, "sm_90" -> h100, "gfx90a" -> mi250x, "gfx942" -> mi300a), or std::nullopt.
std::optional<CostModelParams> costModelForArch(llvm::StringRef arch);

/// Predicted registers per thread.
double predictRegisters(const KernelMetrics &m, const CostModelParams &p);
/// Predicted DRAM bytes (read + written) of one call.
double predictBytes(const KernelMetrics &m, const CostModelParams &p);
/// Predicted seconds of one call (launch, kernel, reduction read-back).
double predictSeconds(const KernelMetrics &m, const CostModelParams &p);

/// The measures of a fused group from those of its members, in execution order, before the group exists. `datIds[i][k]` is
/// the chain-level identity of member i's k-th dat (KernelMetrics::dats). A later member's zero-offset read of a dat an
/// earlier member stored is forwarded (no load, a value kept live); every write is stored (dead writes are not known yet).
KernelMetrics composeMetrics(llvm::ArrayRef<const KernelMetrics *> members, llvm::ArrayRef<std::vector<int>> datIds);

} // namespace ops_mlir::ops

#endif // OPS_MLIR_ANALYSIS_FUSIONCOSTMODEL_H
