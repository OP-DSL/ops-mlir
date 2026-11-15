//===- Executor.h - the chain executor of the OPS JIT -----------------------*- C++ -*-===//
//
// Plan section 4.5. Registered with OPS by ops_jit_init(); at every flush of the lazy queue it receives the loops in
// program order. Runs of claimable loops are lifted into an ops.chain, planned (fused), lowered and compiled per
// group, and executed with the per-loop steps of ops_lazy_executor.h around each group. Everything else runs with
// ops_lazy_execute_default().
//
//===----------------------------------------------------------------------===//

#ifndef OPS_MLIR_RUNTIME_EXECUTOR_H
#define OPS_MLIR_RUNTIME_EXECUTOR_H

#include "ops-mlir/Runtime/Artifact.h"
#include "ops-mlir/Runtime/Binding.h"
#include "ops-mlir/Runtime/GroupCompiler.h"
#include "ops-mlir/Runtime/Options.h"

#include "opdsl/Cache/PersistentCache.h"
#include "opdsl/JIT/JITSession.h"
#include "opdsl/Pipeline/PipelineRegistry.h"

#include "mlir/IR/MLIRContext.h"

#include "ops_lib_core.h"
#include "ops_internal2.h"

#include <chrono>
#include <map>
#include <memory>
#include "ops-mlir/Pipelines/GroupModules.h"

#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace ops_mlir::runtime {

/// What the executor does with a run of loops of one structure.
struct Plan {
  struct Group {
    GroupRecipe recipe;
    std::shared_ptr<GroupCode> code;
    bool device = false; ///< lowered for the GPU: the data are the device copies, reductions come back through buffers
    // OPS_JIT_PROFILE: the static measures of the group's loop, its members (name and local range), calls and time.
    std::string metricsJson, membersJson, datNamesJson;
    mutable uint64_t calls = 0;
    mutable double seconds = 0;
  };
  std::vector<Group> groups;
  std::vector<ReductionRef> reductions;
  std::string declined; ///< non-empty: the run cannot be planned (reason)
};

struct Stats {
  uint64_t flushes = 0, loopsSeen = 0, loopsClaimed = 0, loopsDeclined = 0, groupsExecuted = 0;
  uint64_t planBuilds = 0, planHits = 0, planFailures = 0, groupsDeclined = 0, planDiskHits = 0;
  uint64_t verifyGroups = 0, verifyMismatches = 0;
  std::map<std::string, uint64_t> declineReasons;
  double tClaim = 0, tPlan = 0, tLift = 0, tFrontend = 0, tPlanPasses = 0, tExecute = 0, tBind = 0;
};

class Executor {
public:
  Executor();

  /// The registered chain executor function (OPS calls this).
  static void run(OPS_instance *instance, ops_kernel_descriptor **descs, int n, void *ctx);
  void execute(OPS_instance *instance, ops_kernel_descriptor **descs, int n);

  void printStats() const;
  /// OPS_JIT_PROFILE: one JSON line per group of every plan (measures, members, calls, time) to the file named.
  void writeProfile() const;
  /// OPS_JIT_CHECKSUM: the checksums of the dats as the last flush that wrote each of them left them.
  void printChecksums() const;
  Stats &stats() { return stats_; }
  const CompileStats &compileStats() const { return compiler_->stats(); }

  /// Whether loops that run on a device can be executed: a CUDA driver and device are usable (checked on first use).
  bool deviceReady();

private:
  /// Runs descs[0..n) (all claimed) with the JIT. False: could not (the caller runs them with OPS).
  bool runJit(OPS_instance *instance, ops_kernel_descriptor **descs, int n, const std::vector<const KernelArtifact *> &artifacts);
  std::shared_ptr<Plan> buildPlan(ops_kernel_descriptor **run, int n, const std::vector<std::vector<int>> &ranges,
                                  const std::vector<const KernelArtifact *> &artifacts, const std::string &planKey);
  /// Runs one compiled group on the current data of its loops (see Executor.cpp).
  void runGroup(OPS_instance *instance, const Plan &plan, const Plan::Group &group, ops_kernel_descriptor **run,
                const std::vector<std::vector<int>> &ranges, const std::vector<ops_dat> &slots, bool soa);
  int64_t stageDeviceReductions(const Plan::Group &group, const std::vector<std::vector<int>> &ranges, std::vector<void *> &buffers,
                                std::vector<char> &staging);
  void compileGroups(Plan &plan, std::vector<ops::GroupModule> &groups, std::vector<GroupRecipe> &recipes, ops_kernel_descriptor **run);
  std::string structuralKey(ops_kernel_descriptor **run, int n, const std::vector<std::vector<int>> &ranges,
                            const std::vector<const KernelArtifact *> &artifacts, bool soa);
  mlir::DialectRegistry dialects_;
  std::unique_ptr<mlir::MLIRContext> ctx_;
  std::unique_ptr<ArtifactCache> artifacts_;
  opdsl::PipelineRegistry registry_;
  std::unique_ptr<GroupCompiler> compiler_;
  std::unique_ptr<opdsl::PersistentCache> planCache_; ///< the modules after the plan passes, by plan key (created on first use)
  std::unordered_map<std::string, std::shared_ptr<Plan>> plans_;
  std::set<std::string> dumpedGroups_;
  Stats stats_;
  std::map<std::string, std::pair<double, double>> checksums_; ///< OPS_JIT_CHECKSUM: dat name -> (sum, sum of |x|)
  void recordChecksums(ops_kernel_descriptor **descs, int n);

  /// OPS_JIT_DEAD_WRITES=unsafe: dats whose stores were removed on the assumption that nothing reads them later, with the box
  /// (local coordinates) that is stale. A later loop that reads one stops the run (checkPoison); a write-only loop covering the
  /// box makes the dat valid again.
  struct Poison {
    int rank = 0;
    int64_t lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
    std::string group; ///< first loop of the group that dropped the stores
    std::string name;  ///< of the dat (kept: the dat may be freed by OPS before the exit report)
    int index = -1;    ///< creation index of the dat: a new dat at the address of a freed one is not the stale one
  };
  bool poisonStopped_ = false;
  std::map<ops_dat, Poison> poisoned_;
  void recordPoison(const Plan::Group &g, ops_kernel_descriptor **run, const std::vector<std::vector<int>> &ranges, const std::vector<ops_dat> &slots);
  void checkPoison(ops_kernel_descriptor **descs, int n);
public:
  /// At exit: dats that are still stale (the host may read them).
  void reportPoison() const;
private:
  int deviceState_ = -1; ///< -1 unknown, 0 no device, 1 ready

  // Planning options: the runtime's, or those of the candidate being tried (OPS_JIT_TUNE).
  const Options *planOpts_ = nullptr;
  const Options &planOptions() const;
  /// The plan for a run under the current planning options (built and cached on a miss). `key` receives its plan key.
  std::shared_ptr<Plan> planFor(ops_kernel_descriptor **run, int n, const std::vector<std::vector<int>> &ranges,
                                const std::vector<const KernelArtifact *> &artifacts, bool soa, std::string &key);
  /// OPS_JIT_TUNE: per run (plan key under the runtime's options) the candidate plans tried, their best times, the choice.
  struct TuneState {
    std::vector<double> best;  ///< per candidate, the shortest time measured (inf: not yet)
    std::vector<int> samples;  ///< per candidate, the times measured
    int chosen = -1;
    int next = 0;
    int seen = 0;
  };
  std::unordered_map<std::string, TuneState> tune_;
  std::vector<Options> tuneCandidates_;
  void initTuneCandidates();
  void *scratch_ = nullptr;
  std::vector<char> reductionStaging_; ///< host landing area of the device reduction partials, kept between calls (no zero-fill, no page faults)
  size_t scratchBytes_ = 0;
  /// Device memory for the reduction buffers of a group (grows, never shrinks).
  void *deviceScratch(size_t bytes);
};

/// The process-wide executor.
Executor &executor();

} // namespace ops_mlir::runtime

#endif // OPS_MLIR_RUNTIME_EXECUTOR_H
