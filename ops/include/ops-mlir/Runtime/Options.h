//===- Options.h - run-time options of libopsjit (OPS_JIT_* variables) -----*- C++ -*-===//
//
// Plan section 4.8. Read from the environment by ops_jit_init(); ops_jit_set_option(name, value) overrides one (before
// the first loop is queued: a later change only affects plans built afterwards).
//
//===----------------------------------------------------------------------===//

#ifndef OPS_MLIR_RUNTIME_OPTIONS_H
#define OPS_MLIR_RUNTIME_OPTIONS_H

#include <string>

namespace ops_mlir::runtime {

struct Options {
  bool enabled = true;           ///< OPS_JIT
  std::string claim = "all";     ///< OPS_JIT_CLAIM: all | fused | none
  bool omp = true;               ///< OPS_JIT_CPU: omp (true) | seq
  bool fusion = true;            ///< OPS_JIT_FUSION
  int fusionMax = 8;             ///< OPS_JIT_FUSION_MAX
  bool fusionReorder = true;     ///< OPS_JIT_FUSION_REORDER
  std::string fusionPlacement = "earliest"; ///< OPS_JIT_FUSION_PLACEMENT
  bool fusionGuarded = true;     ///< OPS_JIT_FUSION_GUARDED: fuse loops of different ranges over their bounding box
  double fusionBoxRatio = 1.0;   ///< OPS_JIT_FUSION_BOX_RATIO: largest box volume / sum of the members' volumes
  /// OPS_JIT_FUSION_MODEL: off, auto (the device's parameter set, none on the CPU), a100, h100, mi250x or mi300a: a loop joins a group only
  /// where the fusion cost model predicts a gain (FusePointLocal cost-model); with a model the group budgets default to none
  std::string fusionModel = "off";
  double fusionModelMargin = 0.05; ///< OPS_JIT_FUSION_MODEL_MARGIN: the predicted gain a join needs (share of the time apart)
  std::string deadWrites = "safe"; ///< OPS_JIT_DEAD_WRITES: off | safe | unsafe (ops-eliminate-dead-writes)
  bool fusionRecompute = false;  ///< OPS_JIT_FUSION_RECOMPUTE: fuse across stencil reads by recomputing the producer (one process)
  int recomputeMaxOffsets = 16;  ///< OPS_JIT_RECOMPUTE_MAX_OFFSETS
  int recomputeMaxCost = 200;    ///< OPS_JIT_RECOMPUTE_MAX_COST
  // Group budgets (0: no limit, -1: the default of the target). GPU: 40 dats and 300 operations, from a fit of the registers
  // of the kernels of CloverLeaf 3D and TGV on an A100 (~25 + 0.11 x operations for double precision; the kernels with more
  // than 40 dats need about 2 registers per dat). CPU: 6 dats (CloverLeaf and TGV on 48 cores: larger groups lose up to 14%
  // on TGV, the best for CloverLeaf, 8, is within 1%).
  int fusionMaxDats = -1;        ///< OPS_JIT_FUSION_MAX_DATS
  int fusionMaxLoads = -1;       ///< OPS_JIT_FUSION_MAX_LOADS: distinct points read per group
  int fusionMaxCost = -1;        ///< OPS_JIT_FUSION_MAX_COST: body operations per group
  std::string specialize = "none"; ///< OPS_JIT_SPECIALIZE: none | ranges | shapes
  bool cache = true;             ///< OPS_JIT_CACHE
  std::string cacheDir;          ///< OPS_JIT_CACHE_DIR (empty: the default location)
  bool verify = false;           ///< OPS_JIT_VERIFY
  bool gpuIndex32 = true;        ///< OPS_JIT_GPU_INDEX32: 32-bit address arithmetic in GPU kernels when every dat fits
  int tune = 0;                  ///< OPS_JIT_TUNE: 1: time candidate plans on the first occurrences of each run, keep the fastest; 2: and say so
  int tuneSamples = 3;           ///< OPS_JIT_TUNE_SAMPLES: occurrences timed per candidate (after one that is not timed)
  std::string profile;           ///< OPS_JIT_PROFILE: file for the per-group profile (with OPS_JIT_SYNC=1 on GPUs for kernel times)
  bool syncFlush = false;        ///< OPS_JIT_SYNC_FLUSH: wait for the device at the end of every flush (honest timers in applications)
  bool checksum = false;         ///< OPS_JIT_CHECKSUM: print a checksum of every dat a flush wrote, at exit (end-to-end checks)
  bool explain = false;          ///< OPS_JIT_EXPLAIN: print why a loop is not claimed
  bool plan = false;             ///< OPS_JIT_PLAN: print the groups
  bool trace = false;            ///< OPS_JIT_TRACE: print every group before it runs (to find the one that crashes)
  bool stats = false;            ///< OPS_JIT_STATS: counters and phase times at exit
  std::string dumpDir;           ///< OPS_JIT_DUMP_DIR
  bool dumpData = false;         ///< OPS_JIT_DUMP_DATA: also record the first call of every group (inputs, checksums) for ops-jit-replay
  int runMax = 512;              ///< OPS_JIT_RUN_MAX: most loops compiled and planned together
  bool sync = false;             ///< OPS_JIT_SYNC (device builds)
  double verifyFloatTol = 1e-5;  ///< OPS_JIT_VERIFY_FLOAT_TOL: relative tolerance of verify mode for single precision dats
  double verifyHalfTol = 1e-2;   ///< OPS_JIT_VERIFY_HALF_TOL: relative tolerance of verify mode for half precision dats
  std::string loops = "scf";     ///< OPS_JIT_LOOPS: scf | affine (the CPU lowering goes through the affine dialect)
  std::string affinePasses;      ///< OPS_JIT_AFFINE_PASSES: a pass pipeline run on the affine form (implies loops=affine; + is a comma, ; a blank)
  bool fma = false;              ///< OPS_JIT_FMA: let the CPU code generator fuse multiply-adds (results change in the last bits: verify mode then reports differences)
  std::string printfPolicy = "drop"; ///< OPS_JIT_PRINTF: keep | drop | decline (what to do with printf in kernels)
  /// OPS_JIT_GPU_BLOCK: thread block (x,y,z) of the generated kernels; empty: the runtime's default (gpuBlockOf)
  std::string gpuBlock;
  std::string gpuArch;           ///< OPS_JIT_GPU_ARCH: e.g. sm_80, gfx90a (empty: the device in use)
  std::string ptxasOpts;         ///< OPS_JIT_PTXAS_OPTS: extra ptxas options (e.g. -v)

  /// Reads the OPS_JIT_* environment variables.
  static Options fromEnvironment();

  /// Sets one option by its environment name (e.g. "OPS_JIT_FUSION"). Returns false for an unknown name or value.
  bool set(const std::string &name, const std::string &value);

  /// The options that change generated code or plans, as text: part of the cache keys.
  std::string codegenDigest() const;
};

/// The process-wide options.
Options &options();

} // namespace ops_mlir::runtime

#endif // OPS_MLIR_RUNTIME_OPTIONS_H
