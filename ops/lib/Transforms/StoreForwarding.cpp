#include "ops-mlir/Transforms/StoreForwarding.h"

#include "llvm/ADT/DenseMap.h"

#include <map>
#include <set>
#include <tuple>
#include <vector>

namespace ops_mlir::ops {

using namespace mlir;

namespace {
/// (accessor, offsets, component) of a point of a dat.
using Slot = std::tuple<const void *, std::vector<int64_t>, int64_t>;

/// An accessor can be forwarded only if no other accessor of the loop is for the same dat.
bool exclusiveAccessor(ParLoopOp loop, Value acc) {
  auto arg = dyn_cast<BlockArgument>(acc);
  if (!arg || arg.getOwner() != &loop.getBodyBlock() || arg.getArgNumber() >= loop.getNumDats()) return false;
  Value dat = loop.getDats()[arg.getArgNumber()];
  unsigned uses = 0;
  for (Value d : loop.getDats()) uses += d == dat;
  return uses == 1;
}
} // namespace

void forwardStoresInLoop(ParLoopOp loop) {
  std::map<Slot, Value> stored;
  SmallVector<Operation *> dead;
  std::set<int64_t> forwarded; // operands of which some read was replaced
  for (Operation &op : loop.getBodyBlock().without_terminator()) {
    if (auto write = dyn_cast<WriteOp>(&op)) {
      if (exclusiveAccessor(loop, write.getAcc()))
        stored[{write.getAcc().getAsOpaquePointer(), std::vector<int64_t>(write.getOffsets().begin(), write.getOffsets().end()),
                static_cast<int64_t>(write.getComp())}] = write.getValue();
      continue;
    }
    if (auto read = dyn_cast<ReadOp>(&op)) {
      auto it = stored.find({read.getAcc().getAsOpaquePointer(), std::vector<int64_t>(read.getOffsets().begin(), read.getOffsets().end()),
                             static_cast<int64_t>(read.getComp())});
      if (it != stored.end() && it->second.getType() == read.getType()) {
        read.getResult().replaceAllUsesWith(it->second);
        dead.push_back(read);
        forwarded.insert(cast<BlockArgument>(read.getAcc()).getArgNumber());
      }
      continue;
    }
    if (op.getNumRegions() > 0) {
      // A nested region may write anything it touches: forget those accessors.
      op.walk([&](WriteOp w) {
        for (auto it = stored.begin(); it != stored.end();)
          it = std::get<0>(it->first) == w.getAcc().getAsOpaquePointer() ? stored.erase(it) : std::next(it);
      });
    }
  }
  for (Operation *op : dead) op->erase();
  // Recorded for ops-eliminate-dead-writes (mode=unsafe treats a dat consumed this way as a temporary).
  if (!forwarded.empty()) {
    if (auto old = loop->getAttrOfType<DenseI64ArrayAttr>("ops.forwarded")) forwarded.insert(old.asArrayRef().begin(), old.asArrayRef().end());
    loop->setAttr("ops.forwarded", DenseI64ArrayAttr::get(loop.getContext(), SmallVector<int64_t>(forwarded.begin(), forwarded.end())));
  }
}

void narrowAccessModes(ParLoopOp loop) {
  DenseMap<Value, std::pair<bool, bool>> usage; // accessor -> (read, written)
  loop.getBody().walk([&](Operation *op) {
    if (auto r = dyn_cast<ReadOp>(op)) usage[r.getAcc()].first = true;
    else if (auto r = dyn_cast<ReadDynOp>(op)) usage[r.getAcc()].first = true;
    else if (auto w = dyn_cast<WriteOp>(op)) usage[w.getAcc()].second = true;
  });
  SmallVector<Attribute> accesses(loop.getAccesses().begin(), loop.getAccesses().end());
  bool changed = false;
  for (unsigned i = 0; i < loop.getNumDats(); ++i) {
    if (!exclusiveAccessor(loop, loop.getAccessorArg(i))) continue;
    auto [read, written] = usage.lookup(loop.getAccessorArg(i));
    AccessMode mode = loop.getAccess(i);
    AccessMode narrowed = mode;
    if (mode == AccessMode::RW && !read && written) narrowed = AccessMode::Write;
    else if (mode == AccessMode::RW && read && !written) narrowed = AccessMode::Read;
    if (narrowed != mode) {
      accesses[i] = AccessModeAttr::get(loop.getContext(), narrowed);
      changed = true;
    }
  }
  if (changed) loop.setAccessesAttr(ArrayAttr::get(loop.getContext(), accesses));
}

} // namespace ops_mlir::ops
