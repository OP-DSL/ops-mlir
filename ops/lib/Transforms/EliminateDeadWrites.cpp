//===- EliminateDeadWrites.cpp - drop the stores of temporaries nobody reads -*- C++ -*-===//
//
// After fusion and store forwarding a temporary that is produced and consumed inside one kernel is still stored
// to memory. This pass removes those stores when nothing can observe them:
//
//   * inside the loop, no read of the dat follows its first write (forwarding has replaced them);
//   * after the loop, in execution order, the chain either
//       - overwrites the dat completely before anything reads it (a *kill*: a later loop whose only access to the
//         dat is `write`, writing every component at offset zero unconditionally, over a range that covers the
//         points the store would have written), or
//       - ends, with mode=unsafe, and the loop consumed the dat itself (store forwarding replaced a read of it,
//         `ops.forwarded`): a value produced and used inside one fused kernel is taken to be a temporary.
//
// mode=safe is exact for the chain: the dat's memory is stale between the dropped store and the kill, and no loop
// of the chain reads it in between. mode=unsafe also drops a temporary that the chain never overwrites; that is
// wrong if the host or a later chain reads it after the flush, and is meant for experiments: those removals are recorded in
// `ops.unsafe_dead_dats` and the executor stops the run, saying so, when a later loop reads such a dat.
//
//===----------------------------------------------------------------------===//

#include "ops-mlir/Analysis/ChainDependence.h"
#include "ops-mlir/Dialect/OPS/IR/OPSOps.h"
#include "ops-mlir/Transforms/Passes.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallSet.h"

#include <map>
#include <set>

namespace ops_mlir::ops {

#define GEN_PASS_DEF_ELIMINATEDEADWRITES
#include "ops-mlir/Transforms/Passes.h.inc"

namespace {

using namespace mlir;

/// Per accessor of a loop: its index among the loop's dats.
int accessorIndex(ParLoopOp loop, Value acc) {
  auto arg = dyn_cast<BlockArgument>(acc);
  if (!arg || arg.getOwner() != &loop.getBodyBlock() || arg.getArgNumber() >= loop.getNumDats()) return -1;
  return static_cast<int>(arg.getArgNumber());
}

bool readsOldValue(AccessMode m) { return m != AccessMode::Write; }

bool covers(llvm::ArrayRef<int64_t> outer, llvm::ArrayRef<int64_t> inner) {
  if (isEmpty(inner)) return true;
  if (outer.size() != inner.size()) return false;
  for (size_t k = 0; k < outer.size(); k += 2)
    if (outer[k] > inner[k] || outer[k + 1] < inner[k + 1]) return false;
  return true;
}

struct EliminateDeadWritesPass : public impl::EliminateDeadWritesBase<EliminateDeadWritesPass> {
  using EliminateDeadWritesBase::EliminateDeadWritesBase;

  void runOnOperation() override {
    if (mode == "off") return;
    if (mode != "safe" && mode != "unsafe") {
      getOperation().emitError("ops-eliminate-dead-writes: unknown mode '") << mode << "' (off, safe or unsafe)";
      return signalPassFailure();
    }
    for (ChainOp chain : getOperation().getOps<ChainOp>())
      if (failed(runOnChain(chain))) return signalPassFailure();
  }

  /// True if `loop` overwrites dat `dat` (by id) everywhere in `box` before reading it: every operand on the dat is
  /// write-only, and for every component there is a top-level `ops.write` at offset zero of one of those operands.
  static bool kills(const LoopInfo &info, int dat, llvm::ArrayRef<int64_t> box) {
    ParLoopOp loop = info.op;
    if (!loop || loop.isBodyEmpty()) return false;
    SmallVector<unsigned> operands;
    for (auto [i, a] : llvm::enumerate(info.args)) {
      if (a.dat != dat) continue;
      if (a.access != AccessMode::Write) return false;
      operands.push_back(i);
    }
    if (operands.empty()) return false;
    if (!covers(info.range, box)) return false;
    auto datType = cast<DatType>(loop.getDats()[operands.front()].getType());
    llvm::SmallSet<int64_t, 4> comps;
    for (Operation &op : loop.getBodyBlock().without_terminator()) {
      auto w = dyn_cast<WriteOp>(&op);
      if (!w) continue;
      int i = accessorIndex(loop, w.getAcc());
      if (i < 0 || info.args[i].dat != dat) continue;
      if (llvm::any_of(w.getOffsets(), [](int64_t o) { return o != 0; })) continue;
      comps.insert(static_cast<int64_t>(w.getComp()));
    }
    // A strided operand writes along whole lines; only stride 1 is a plain point write.
    for (unsigned i : operands)
      for (int64_t s : loop.getStencil(i).getStrides())
        if (s != 1) return false;
    return static_cast<int64_t>(comps.size()) == datType.getNcomp();
  }

  LogicalResult runOnChain(ChainOp chain) {
    auto extracted = extractLoops(chain);
    if (failed(extracted)) return failure();
    std::vector<LoopInfo> &loops = *extracted;
    Builder b(chain.getContext());

    for (size_t g = 0; g < loops.size(); ++g) {
      LoopInfo &info = loops[g];
      ParLoopOp loop = info.op;
      if (!loop || loop.isBodyEmpty() || info.hasReduction) continue;

      // The dats the loop writes, with their write footprint.
      std::map<int, Range> written;
      for (const ArgInfo &a : info.args)
        if (a.writes) written[a.dat] = boundingBox(written[a.dat], a.writeBox);

      // Inside the loop: a read of the dat after its first write keeps the stores.
      std::set<int> readAfterWrite, seenWrite;
      loop.getBody().walk<WalkOrder::PreOrder>([&](Operation *op) {
        Value acc;
        bool isWrite = false;
        if (auto w = dyn_cast<WriteOp>(op)) acc = w.getAcc(), isWrite = true;
        else if (auto r = dyn_cast<ReadOp>(op)) acc = r.getAcc();
        else if (auto r = dyn_cast<ReadDynOp>(op)) acc = r.getAcc();
        else return;
        int i = accessorIndex(loop, acc);
        if (i < 0) return;
        int dat = info.args[i].dat;
        if (isWrite) seenWrite.insert(dat);
        else if (seenWrite.count(dat)) readAfterWrite.insert(dat);
      });

      // Dats the loop consumes itself (store forwarding replaced a read of a value it had stored): the evidence that a dat is
      // a temporary that mode=unsafe needs.
      std::set<int> consumed;
      if (auto fwd = loop->getAttrOfType<DenseI64ArrayAttr>("ops.forwarded"))
        for (int64_t i : fwd.asArrayRef())
          if (i >= 0 && i < static_cast<int64_t>(info.args.size())) consumed.insert(info.args[i].dat);

      SmallVector<int64_t> deadOperands, unsafeOperands;
      for (const auto &[dat, box] : written) {
        if (readAfterWrite.count(dat)) continue;
        // After the loop: the first later loop that touches the written points decides.
        bool dead = mode == "unsafe" && consumed.count(dat);
        bool killed = false; // a later loop of the chain overwrites the stored points: the removal is exact (safe)
        for (size_t l = g + 1; l < loops.size(); ++l) {
          const LoopInfo &later = loops[l];
          bool reads = false, touches = false;
          for (const ArgInfo &a : later.args) {
            if (a.dat != dat) continue;
            touches = true;
            if (readsOldValue(a.access) && (overlaps(a.readBox, box) || overlaps(a.writeBox, box))) reads = true;
          }
          if (!touches) continue;
          if (reads) {
            dead = false;
            break;
          }
          if (kills(later, dat, box)) {
            dead = true;
            killed = true;
            break;
          }
        }
        if (!dead) continue;

        // Remove every store to the dat in the loop.
        SmallVector<WriteOp> stores;
        loop.getBody().walk([&](WriteOp w) {
          int i = accessorIndex(loop, w.getAcc());
          if (i >= 0 && info.args[i].dat == dat) stores.push_back(w);
        });
        for (WriteOp w : stores) w.erase();
        for (auto [i, a] : llvm::enumerate(info.args))
          if (a.dat == dat) {
            deadOperands.push_back(static_cast<int64_t>(i));
            // Only the assumption that nothing after this chain reads the dat justifies this removal: the executor watches for it.
            if (!killed) unsafeOperands.push_back(static_cast<int64_t>(i));
          }
        ++numDeadDats;
      }
      if (deadOperands.empty()) continue;

      // The operands are no longer written: read-only (the loop may still read them before the removed store).
      SmallVector<Attribute> accesses(loop.getAccesses().begin(), loop.getAccesses().end());
      for (int64_t i : deadOperands) accesses[i] = AccessModeAttr::get(chain.getContext(), AccessMode::Read);
      loop.setAccessesAttr(b.getArrayAttr(accesses));
      loop->setAttr("ops.dead_dats", b.getDenseI64ArrayAttr(deadOperands));
      if (!unsafeOperands.empty()) loop->setAttr("ops.unsafe_dead_dats", b.getDenseI64ArrayAttr(unsafeOperands));
    }

    // A loop left without stores (and without reductions or prints) does nothing: remove it here, keeping ops.range_values
    // aligned with the loops (the canonicaliser would erase it without updating the chain's attribute, and every later
    // loop's concrete range would then be its predecessor's: wrong under ops-specialize).
    auto ranges = chain->getAttrOfType<ArrayAttr>("ops.range_values");
    SmallVector<ParLoopOp> all;
    for (Operation &op : chain.getBody().front())
      if (auto l = dyn_cast<ParLoopOp>(&op)) all.push_back(l);
    if (ranges && ranges.size() == all.size()) {
      SmallVector<Attribute> kept;
      bool erased = false;
      for (auto [i, l] : llvm::enumerate(all)) {
        bool inert = l->getNumResults() == 0 && !l.isBodyEmpty();
        l.getBody().walk([&](Operation *op) {
          if (isa<WriteOp, PrintOp, ReduceOp>(op)) inert = false;
        });
        if (inert) {
          l.erase();
          erased = true;
          ++numDeadLoops;
          continue;
        }
        kept.push_back(ranges[i]);
      }
      if (erased) chain->setAttr("ops.range_values", b.getArrayAttr(kept));
    }
    return success();
  }
};

} // namespace

} // namespace ops_mlir::ops
