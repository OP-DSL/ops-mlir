#include "ops-mlir/Analysis/FusionCostModel.h"
#include "ops-mlir/Analysis/FusionPlanner.h"
#include "ops-mlir/Analysis/KernelMetrics.h"
#include "ops-mlir/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"

#include <algorithm>
#include <map>
#include <set>
#include <tuple>

namespace ops_mlir::ops {

#define GEN_PASS_DEF_FUSEPOINTLOCAL
#include "ops-mlir/Transforms/Passes.h.inc"

namespace {

using namespace mlir;

/// What a fused loop does to one dat: the join of what its members do.
struct FusedOperand {
  Value dat;
  bool reads = false, writes = false, inc = true; // inc: every member access is inc
  int64_t rank = 0;
  std::vector<int64_t> strides;
  std::vector<std::vector<int64_t>> points;

  AccessMode mode() const {
    if (inc && writes) return AccessMode::Inc;
    if (reads && writes) return AccessMode::RW;
    return writes ? AccessMode::Write : AccessMode::Read;
  }
};

/// Re-evaluates a producer's kernel at an offset from the current point: clones the backward slice of the value the
/// producer stores, with every read and global index shifted by the offset. Reads of the producer's inputs (which no
/// member of the group writes) and whole recomputed values are reused within the block they were created in.
struct Recomputer {
  using ReadKey = std::tuple<Block *, const void *, std::vector<int64_t>, int64_t>;
  using ValueKey = std::tuple<Block *, Operation *, std::vector<int64_t>>;
  std::map<ReadKey, Value> reads;
  std::map<ValueKey, Value> values;

  Value value(OpBuilder &b, ParLoopOp producer, WriteOp store, ArrayRef<int64_t> offset, IRMapping mapper) {
    Block *block = b.getInsertionBlock();
    std::vector<int64_t> off(offset.begin(), offset.end());
    ValueKey vkey{block, store.getOperation(), off};
    if (auto it = values.find(vkey); it != values.end() && dominates(it->second, b)) return it->second;

    // The slice: top-level ops of the producer's body the stored value depends on (through operands and through values
    // used inside their regions), in body order.
    Block &pbody = producer.getBodyBlock();
    llvm::SetVector<Operation *> slice;
    SmallVector<Value> work{store.getValue()};
    while (!work.empty()) {
      Value v = work.pop_back_val();
      Operation *def = v.getDefiningOp();
      if (!def) continue;
      Operation *top = pbody.findAncestorOpInBlock(*def);
      if (!top || !slice.insert(top)) continue;
      top->walk([&](Operation *inner) {
        for (Value operand : inner->getOperands()) work.push_back(operand);
      });
    }
    SmallVector<Operation *> ordered(slice.begin(), slice.end());
    llvm::sort(ordered, [](Operation *a, Operation *c) { return a->isBeforeInBlock(c); });

    for (Operation *op : ordered) {
      if (auto r = dyn_cast<ReadOp>(op)) {
        Value acc = mapper.lookupOrDefault(r.getAcc());
        std::vector<int64_t> at(r.getOffsets().begin(), r.getOffsets().end());
        for (size_t d = 0; d < at.size() && d < off.size(); ++d) at[d] += off[d];
        ReadKey key{block, acc.getAsOpaquePointer(), at, static_cast<int64_t>(r.getComp())};
        auto it = reads.find(key);
        if (it != reads.end() && dominates(it->second, b)) {
          mapper.map(r.getResult(), it->second);
          continue;
        }
        auto clone = cast<ReadOp>(b.clone(*op, mapper));
        clone.setOffsets(at);
        reads[key] = clone.getResult();
        continue;
      }
      Operation *clone = b.clone(*op, mapper);
      shift(clone, off);
    }
    Value result = mapper.lookupOrDefault(store.getValue());
    values[vkey] = result;
    return result;
  }

  /// A cached value can be used at the insertion point: defined in the same block, before it (the caches are per block).
  static bool dominates(Value v, OpBuilder &b) {
    Operation *def = v.getDefiningOp();
    if (!def) return true;
    if (def->getBlock() != b.getInsertionBlock()) return false;
    return b.getInsertionPoint() == b.getInsertionBlock()->end() || def->isBeforeInBlock(&*b.getInsertionPoint());
  }

  /// Shifts the reads and global indices nested in a cloned op by `off`.
  static void shift(Operation *root, ArrayRef<int64_t> off) {
    SmallVector<IndexOp> indices;
    root->walk([&](Operation *op) {
      if (auto r = dyn_cast<ReadOp>(op)) {
        SmallVector<int64_t> at(r.getOffsets().begin(), r.getOffsets().end());
        for (size_t d = 0; d < at.size() && d < off.size(); ++d) at[d] += off[d];
        r.setOffsets(at);
      } else if (auto i = dyn_cast<IndexOp>(op)) {
        indices.push_back(i);
      }
    });
    for (IndexOp i : indices) {
      int64_t o = i.getDim() < off.size() ? off[i.getDim()] : 0;
      if (o == 0) continue;
      OpBuilder ib(i->getBlock(), std::next(Block::iterator(i)));
      Value c = arith::ConstantIntOp::create(ib, i.getLoc(), o, 32);
      auto sum = arith::AddIOp::create(ib, i.getLoc(), i.getResult(), c);
      i.getResult().replaceAllUsesExcept(sum.getResult(), sum.getOperation());
    }
  }
};

struct FusePointLocalPass : public impl::FusePointLocalBase<FusePointLocalPass> {
  using FusePointLocalBase::FusePointLocalBase;

  void runOnOperation() override {
    if (placement != "earliest" && placement != "latest" && placement != "traffic") {
      getOperation().emitError("ops-fuse-point-local: unknown placement '") << placement << "' (earliest, latest or traffic)";
      return signalPassFailure();
    }
    if (!costModel.empty() && !costModelByName(costModel)) {
      getOperation().emitError("ops-fuse-point-local: unknown cost model '") << costModel << "' (a100, h100, mi250x or mi300a)";
      return signalPassFailure();
    }
    for (ChainOp chain : getOperation().getOps<ChainOp>())
      if (failed(fuseChain(chain))) return signalPassFailure();
  }

  LogicalResult fuseChain(ChainOp chain) {
    for (Operation &op : chain.getBody().front())
      if (auto loop = dyn_cast<ParLoopOp>(&op))
        if (loop.getKernel() && loop.isBodyEmpty())
          return loop.emitError("the kernel of this loop is not materialised: run ops-materialize-kernels first");

    auto extracted = extractLoops(chain);
    if (failed(extracted)) return failure();
    std::vector<LoopInfo> &loops = *extracted;

    FusionOptions opts;
    opts.maxGroupSize = std::max<int64_t>(1, maxLoops);
    opts.reorder = reorder;
    opts.allowGuarded = guarded;
    opts.recompute = recompute;
    opts.recomputeMaxOffsets = recomputeMaxOffsets;
    opts.recomputeMaxCost = recomputeMaxCost;
    opts.maxGroupDats = maxDats;
    opts.maxGroupLoads = maxLoads;
    opts.maxGroupCost = maxCost;
    opts.boxRatio = boxRatio;
    opts.placement = placement == "latest"    ? FusionOptions::Placement::Latest
                     : placement == "traffic" ? FusionOptions::Placement::Traffic
                                              : FusionOptions::Placement::Earliest;
    // The cost model's verdict: the group with the loop against the two apart, from the loops' own measures.
    std::optional<CostModelParams> model = costModel.empty() ? std::nullopt : costModelByName(costModel);
    std::vector<KernelMetrics> measures;
    std::vector<std::vector<int>> datIds;
    std::vector<double> alone;
    if (model) {
      for (const LoopInfo &l : loops) {
        measures.push_back(computeKernelMetrics(l.op, l.range));
        std::vector<int> ids;
        for (const DatMetrics &d : measures.back().dats) ids.push_back(d.operand < l.args.size() ? l.args[d.operand].dat : -1);
        datIds.push_back(std::move(ids));
        alone.push_back(predictSeconds(measures.back(), *model));
      }
      const double margin = costModelMargin;
      opts.accept = [&, margin](ArrayRef<size_t> group, size_t loop) {
        std::vector<const KernelMetrics *> ms;
        std::vector<std::vector<int>> ids;
        for (size_t g : group) {
          ms.push_back(&measures[g]);
          ids.push_back(datIds[g]);
        }
        const double before = group.size() == 1 ? alone[group.front()] : predictSeconds(composeMetrics(ms, ids), *model);
        ms.push_back(&measures[loop]);
        ids.push_back(datIds[loop]);
        const double joined = predictSeconds(composeMetrics(ms, ids), *model);
        return joined <= (before + alone[loop]) * (1 - margin);
      };
    }
    FusionPlan plan = planFusion(loops, opts);
    // The planner's measures of each kernel, for diagnostics and for calibrating the budgets.
    auto metrics = [&](const FusedGroup &g) {
      return DenseI64ArrayAttr::get(chain.getContext(), {g.numDats, g.numLoads, g.cost, static_cast<int64_t>(g.recompute.size())});
    };
    for (const FusedGroup &g : plan.groups)
      if (g.loops.size() == 1) loops[g.loops.front()].op->setAttr("ops.group_metrics", metrics(g));

    bool identity = true;
    for (size_t g = 0; g < plan.groups.size(); ++g)
      identity &= plan.groups[g].loops.size() == 1 && plan.groups[g].loops[0] == g;
    if (identity) return success();

    // Segments: the loops between two reductions. A segment is rebuilt right before the operation that follows
    // its last loop; reductions stay where they are, so nothing moves across them.
    std::vector<size_t> segmentOf(loops.size());
    size_t segment = 0;
    for (size_t i = 0; i < loops.size(); ++i) {
      if (loops[i].hasReduction) {
        if (i > 0 && !loops[i - 1].hasReduction) ++segment;
        segmentOf[i] = segment++;
      } else {
        segmentOf[i] = segment;
      }
    }
    std::map<size_t, Operation *> sentinel; // segment -> operation after its last loop
    for (size_t i = 0; i < loops.size(); ++i)
      if (!loops[i].hasReduction) sentinel[segmentOf[i]] = loops[i].op->getNextNode();

    DenseMap<Operation *, Range> finalRange;
    SmallVector<ParLoopOp> toErase;
    for (const FusedGroup &g : plan.groups) {
      const LoopInfo &first = loops[g.loops.front()];
      if (first.hasReduction) {
        finalRange[first.op] = first.range;
        continue;
      }
      Operation *before = sentinel[segmentOf[g.loops.front()]];
      if (g.loops.size() == 1) {
        first.op->moveBefore(before);
        finalRange[first.op] = first.range;
        continue;
      }
      OpBuilder b(before);
      ParLoopOp fused = buildFused(b, loops, g);
      if (!fused) return failure();
      fused->setAttr("ops.group_metrics", metrics(g));
      finalRange[fused] = g.range;
      for (size_t l : g.loops) toErase.push_back(loops[l].op);
    }
    for (ParLoopOp old : toErase) old.erase();

    SmallVector<Attribute> ranges;
    Builder b(chain.getContext());
    for (Operation &op : chain.getBody().front())
      if (auto loop = dyn_cast<ParLoopOp>(&op)) ranges.push_back(b.getDenseI64ArrayAttr(finalRange.lookup(loop)));
    chain->setAttr("ops.range_values", b.getArrayAttr(ranges));
    return success();
  }

  ParLoopOp buildFused(OpBuilder &b, std::vector<LoopInfo> &loops, const FusedGroup &group) {
    SmallVector<ParLoopOp> members;
    for (size_t l : group.loops) members.push_back(loops[l].op);
    MLIRContext *ctx = b.getContext();

    // Union of the dat operands.
    SmallVector<FusedOperand> operands;
    DenseMap<Value, unsigned> operandOf;
    for (ParLoopOp m : members) {
      for (unsigned i = 0; i < m.getNumDats(); ++i) {
        Value dat = m.getDats()[i];
        auto [it, inserted] = operandOf.try_emplace(dat, operands.size());
        if (inserted) {
          FusedOperand o;
          o.dat = dat;
          o.rank = m.getStencil(i).getRank();
          o.strides.assign(m.getStencil(i).getStrides().begin(), m.getStencil(i).getStrides().end());
          operands.push_back(std::move(o));
        }
        FusedOperand &o = operands[it->second];
        AccessMode mode = m.getAccess(i);
        o.reads |= mode == AccessMode::Read || mode == AccessMode::RW || mode == AccessMode::Inc ||
                   mode == AccessMode::Min || mode == AccessMode::Max;
        o.writes |= mode != AccessMode::Read;
        o.inc &= mode == AccessMode::Inc;
        StencilAttr stencil = m.getStencil(i);
        if (!std::equal(o.strides.begin(), o.strides.end(), stencil.getStrides().begin(), stencil.getStrides().end())) {
          m.emitError("the same dat is accessed with different strides in loops that would be fused");
          return nullptr;
        }
        for (int64_t p = 0; p < stencil.getNumPoints(); ++p) {
          std::vector<int64_t> point(stencil.getPoint(p).begin(), stencil.getPoint(p).end());
          if (std::find(o.points.begin(), o.points.end(), point) == o.points.end()) o.points.push_back(point);
        }
      }
    }
    // A write-only mode is only right if no member reads (checked above through `reads`); the join of read and
    // write is rw.

    SmallVector<Value> datValues, scalarValues;
    SmallVector<Attribute> accesses, stencils;
    SmallVector<Type> blockTypes;
    for (FusedOperand &o : operands) {
      datValues.push_back(o.dat);
      accesses.push_back(AccessModeAttr::get(ctx, o.mode()));
      SmallVector<int64_t> flat;
      for (auto &p : o.points) flat.append(p.begin(), p.end());
      stencils.push_back(StencilAttr::get(ctx, o.rank, flat, o.strides));
      auto dat = cast<DatType>(o.dat.getType());
      blockTypes.push_back(AccType::get(ctx, dat.getElementType(), dat.getRank(), dat.getNcomp()));
    }
    DenseMap<Value, unsigned> scalarOf;
    for (ParLoopOp m : members)
      for (Value s : m.getScalars())
        if (scalarOf.try_emplace(s, scalarValues.size()).second) {
          scalarValues.push_back(s);
          blockTypes.push_back(s.getType());
        }

    ParLoopOp first = members.front();
    SmallVector<Location> memberLocs;
    for (ParLoopOp m : members) memberLocs.push_back(m.getLoc());
    Location loc = FusedLoc::get(ctx, memberLocs);
    SmallVector<Value> range(first.getRange().begin(), first.getRange().end());

    // Guarded group: the loop runs over the bounding box of the members (minimum of the lower bounds, maximum of the upper
    // bounds, computed in the chain from the members' range operands); a member whose range is smaller than the box runs under
    // `ops.point_in` of its own range, whose bounds become index scalars of the fused loop.
    std::vector<bool> guardedMember(members.size(), false);
    if (group.guarded) {
      for (size_t k = 0; k < members.size(); ++k) guardedMember[k] = loops[group.loops[k]].range != group.range;
      for (size_t slot = 0; slot < range.size(); ++slot) {
        Value v = range[slot];
        for (size_t k = 1; k < members.size(); ++k) {
          Value w = members[k].getRange()[slot];
          if (w == v) continue;
          v = (slot % 2 == 0) ? arith::MinSIOp::create(b, loc, v, w).getResult() : arith::MaxSIOp::create(b, loc, v, w).getResult();
        }
        range[slot] = v;
      }
      for (size_t k = 0; k < members.size(); ++k)
        if (guardedMember[k])
          for (Value bound : members[k].getRange())
            if (scalarOf.try_emplace(bound, scalarValues.size()).second) {
              scalarValues.push_back(bound);
              blockTypes.push_back(bound.getType());
            }
    }

    // Recomputation: per consumer member, the producers whose stores it re-evaluates at the neighbouring points it reads.
    // A producer whose range does not contain every point a consumer reads it at needs its range in the body (a guard).
    std::map<size_t, std::vector<size_t>> producersOf; // member index of consumer -> member indices of producers
    std::set<size_t> guardedProducers;
    auto memberIndex = [&](size_t loop) {
      return static_cast<size_t>(std::find(group.loops.begin(), group.loops.end(), loop) - group.loops.begin());
    };
    for (auto [pl, cl] : group.recompute) {
      size_t pk = memberIndex(pl), ck = memberIndex(cl);
      producersOf[ck].push_back(pk);
      ParLoopOp producer = members[pk], consumer = members[ck];
      for (unsigned i = 0; i < consumer.getNumDats(); ++i) {
        if (!writesDat(producer, consumer.getDats()[i])) continue;
        StencilAttr st = consumer.getStencil(i);
        for (int64_t q = 0; q < st.getNumPoints(); ++q) {
          ArrayRef<int64_t> o = st.getPoint(q);
          if (!contains(loops[pl].range, loops[cl].range, o)) guardedProducers.insert(pk);
        }
      }
    }
    for (size_t pk : guardedProducers)
      for (Value bound : members[pk].getRange())
        if (scalarOf.try_emplace(bound, scalarValues.size()).second) {
          scalarValues.push_back(bound);
          blockTypes.push_back(bound.getType());
        }
    auto fused = ParLoopOp::create(b, loc, TypeRange{}, range, datValues, scalarValues, FlatSymbolRefAttr(),
                                   b.getI64IntegerAttr(-1), b.getI64IntegerAttr(first.getBlock()),
                                   b.getArrayAttr(accesses), b.getArrayAttr(stencils), ArrayAttr());
    SmallVector<Attribute> memberIds;
    for (ParLoopOp m : members) memberIds.push_back(b.getI64IntegerAttr(static_cast<int64_t>(m.getLoopId())));
    fused->setAttr("ops.fused_loops", b.getArrayAttr(memberIds));

    SmallVector<Location> argLocs(blockTypes.size(), loc);
    OpBuilder::InsertionGuard guard(b);
    Block *body = b.createBlock(&fused.getBody(), {}, blockTypes, argLocs);
    auto memberMapper = [&](ParLoopOp m) {
      IRMapping mapper;
      for (unsigned i = 0; i < m.getNumDats(); ++i)
        mapper.map(m.getAccessorArg(i), body->getArgument(operandOf.lookup(m.getDats()[i])));
      for (unsigned i = 0; i < m.getScalars().size(); ++i)
        mapper.map(m.getScalarArg(i), body->getArgument(operands.size() + scalarOf.lookup(m.getScalars()[i])));
      return mapper;
    };
    std::set<int64_t> consumedOperands; // fused operands whose values a consumer recomputed (ops.forwarded)
    Recomputer recomputer;
    for (auto [k, m] : llvm::enumerate(members)) {
      IRMapping mapper = memberMapper(m);
      SmallVector<Operation *> cloned;
      OpBuilder::InsertionGuard memberGuard(b);
      if (guardedMember[k]) {
        SmallVector<Value> bounds;
        for (Value bound : m.getRange()) bounds.push_back(body->getArgument(operands.size() + scalarOf.lookup(bound)));
        Value inside = PointInOp::create(b, m.getLoc(), b.getI1Type(), bounds);
        auto guard = scf::IfOp::create(b, m.getLoc(), inside, /*withElseRegion=*/false);
        b.setInsertionPoint(guard.thenBlock()->getTerminator());
      }
      for (Operation &op : m.getBodyBlock().without_terminator()) cloned.push_back(b.clone(op, mapper));
      auto prods = producersOf.find(k);
      if (prods == producersOf.end()) continue;

      // The consumer's reads across points of what a producer stores become the producer's computation at that point.
      SmallVector<ReadOp> reads;
      for (Operation *op : cloned)
        op->walk([&](ReadOp r) {
          if (llvm::any_of(r.getOffsets(), [](int64_t o) { return o != 0; })) reads.push_back(r);
        });
      for (ReadOp r : reads) {
        Value dat = fusedDat(fused, r.getAcc());
        if (!dat) continue;
        for (size_t pk : prods->second) {
          ParLoopOp producer = members[pk];
          WriteOp store = lastStore(producer, dat, static_cast<int64_t>(r.getComp()));
          if (!store) continue;
          OpBuilder rb(r);
          SmallVector<int64_t> offset(r.getOffsets().begin(), r.getOffsets().end());
          Value v;
          if (!guardedProducers.count(pk)) {
            v = recomputer.value(rb, producer, store, offset, memberMapper(producer));
          } else {
            // Inside the producer's range: recompute; outside it the producer never stored there: the value in memory.
            SmallVector<Value> bounds;
            for (auto [slot, bound] : llvm::enumerate(producer.getRange())) {
              Value x = body->getArgument(operands.size() + scalarOf.lookup(bound));
              int64_t o = offset[slot / 2];
              if (o != 0) x = arith::SubIOp::create(rb, r.getLoc(), x, arith::ConstantIndexOp::create(rb, r.getLoc(), o));
              bounds.push_back(x);
            }
            Value inside = PointInOp::create(rb, r.getLoc(), rb.getI1Type(), bounds);
            auto sel = scf::IfOp::create(rb, r.getLoc(), TypeRange{r.getType()}, inside, /*withElseRegion=*/true);
            OpBuilder tb = OpBuilder::atBlockEnd(sel.thenBlock());
            Value rv = recomputer.value(tb, producer, store, offset, memberMapper(producer));
            scf::YieldOp::create(tb, r.getLoc(), rv);
            OpBuilder eb = OpBuilder::atBlockEnd(sel.elseBlock());
            Operation *old = eb.clone(*r);
            scf::YieldOp::create(eb, r.getLoc(), old->getResult(0));
            v = sel.getResult(0);
          }
          r.getResult().replaceAllUsesWith(v);
          llvm::erase(cloned, r.getOperation());
          r.erase();
          consumedOperands.insert(operandOf.lookup(dat));
          break;
        }
      }
      // Every cross-point read of a recomputed dat must have been redirected: a read left behind would see whatever the
      // producer has or has not stored at that point yet.
      bool left = false;
      for (Operation *op : cloned)
        op->walk([&](Operation *inner) {
          Value acc;
          bool cross = false;
          if (auto r = dyn_cast<ReadOp>(inner)) {
            acc = r.getAcc();
            cross = llvm::any_of(r.getOffsets(), [](int64_t o) { return o != 0; });
          } else if (auto r = dyn_cast<ReadDynOp>(inner)) {
            acc = r.getAcc();
            cross = true;
          }
          if (!cross) return;
          Value dat = fusedDat(fused, acc);
          for (size_t pk : prods->second)
            if (dat && writesDat(members[pk], dat)) left = true;
        });
      if (left) {
        m.emitError("ops-fuse-point-local: a read across points of a recomputed dat could not be redirected to the recomputation");
        return nullptr;
      }
    }
    YieldOp::create(b, loc);
    if (!group.recompute.empty()) {
      widenStencils(fused);
      if (!consumedOperands.empty())
        fused->setAttr("ops.forwarded", b.getDenseI64ArrayAttr(SmallVector<int64_t>(consumedOperands.begin(), consumedOperands.end())));
    }
    return fused;
  }

  /// The dat behind an accessor of the fused loop.
  static Value fusedDat(ParLoopOp fused, Value acc) {
    auto arg = dyn_cast<BlockArgument>(acc);
    if (!arg || arg.getOwner() != &fused.getBodyBlock() || arg.getArgNumber() >= fused.getNumDats()) return {};
    return fused.getDats()[arg.getArgNumber()];
  }

  static bool writesDat(ParLoopOp loop, Value dat) {
    for (unsigned i = 0; i < loop.getNumDats(); ++i)
      if (loop.getDats()[i] == dat && loop.getAccess(i) != AccessMode::Read) return true;
    return false;
  }

  /// The last top-level store of `loop` to component `comp` of `dat` at offset zero.
  static WriteOp lastStore(ParLoopOp loop, Value dat, int64_t comp) {
    WriteOp found;
    for (Operation &op : loop.getBodyBlock().without_terminator())
      if (auto w = dyn_cast<WriteOp>(&op)) {
        auto arg = dyn_cast<BlockArgument>(w.getAcc());
        if (arg && arg.getArgNumber() < loop.getNumDats() && loop.getDats()[arg.getArgNumber()] == dat &&
            static_cast<int64_t>(w.getComp()) == comp && llvm::all_of(w.getOffsets(), [](int64_t o) { return o == 0; }))
          found = w;
      }
    return found;
  }

  /// Every point of `inner` shifted by `offset` lies in `outer`.
  static bool contains(ArrayRef<int64_t> outer, ArrayRef<int64_t> inner, ArrayRef<int64_t> offset) {
    for (size_t d = 0; 2 * d < inner.size(); ++d) {
      int64_t o = d < offset.size() ? offset[d] : 0;
      if (inner[2 * d] + o < outer[2 * d] || inner[2 * d + 1] + o > outer[2 * d + 1]) return false;
    }
    return true;
  }

  /// The stencils of the fused loop's operands extended by the offsets its body accesses (recomputed producers read
  /// their inputs at the sum of the consumer's and their own offsets).
  static void widenStencils(ParLoopOp fused) {
    std::vector<std::vector<std::vector<int64_t>>> points(fused.getNumDats());
    for (unsigned i = 0; i < fused.getNumDats(); ++i) {
      StencilAttr st = fused.getStencil(i);
      for (int64_t q = 0; q < st.getNumPoints(); ++q) points[i].push_back(std::vector<int64_t>(st.getPoint(q).begin(), st.getPoint(q).end()));
    }
    auto add = [&](Value acc, ArrayRef<int64_t> o) {
      auto arg = dyn_cast<BlockArgument>(acc);
      if (!arg || arg.getOwner() != &fused.getBodyBlock() || arg.getArgNumber() >= fused.getNumDats()) return;
      std::vector<int64_t> p(o.begin(), o.end());
      auto &list = points[arg.getArgNumber()];
      if (std::find(list.begin(), list.end(), p) == list.end()) list.push_back(p);
    };
    fused.getBody().walk([&](Operation *op) {
      if (auto r = dyn_cast<ReadOp>(op)) add(r.getAcc(), r.getOffsets());
      else if (auto w = dyn_cast<WriteOp>(op)) add(w.getAcc(), w.getOffsets());
    });
    SmallVector<Attribute> stencils;
    for (unsigned i = 0; i < fused.getNumDats(); ++i) {
      StencilAttr st = fused.getStencil(i);
      SmallVector<int64_t> flat;
      for (auto &p : points[i]) flat.append(p.begin(), p.end());
      stencils.push_back(StencilAttr::get(fused.getContext(), st.getRank(), flat, st.getStrides()));
    }
    fused.setStencilsAttr(ArrayAttr::get(fused.getContext(), stencils));
  }
};

} // namespace

} // namespace ops_mlir::ops
