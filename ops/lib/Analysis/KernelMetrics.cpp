#include "ops-mlir/Analysis/KernelMetrics.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include "llvm/ADT/DenseMap.h"

#include <algorithm>
#include <set>
#include <sstream>
#include <tuple>

namespace ops_mlir::ops {

using namespace mlir;

namespace {

int64_t words(Type t) {
  if (isa<IndexType>(t)) return 2;
  if (t.isIntOrFloat()) return t.getIntOrFloatBitWidth() > 32 ? 2 : 1;
  return 0; // accessors, reductions: not data values
}

void classify(Operation *op, KernelMetrics &m) {
  if (isa<arith::AddFOp, arith::SubFOp, arith::NegFOp, arith::MaximumFOp, arith::MinimumFOp, arith::MaxNumFOp, arith::MinNumFOp,
          math::AbsFOp>(op))
    ++m.fadd;
  else if (isa<arith::MulFOp>(op)) ++m.fmul;
  else if (isa<arith::DivFOp, arith::RemFOp>(op)) ++m.fdiv;
  else if (isa<math::SqrtOp, math::RsqrtOp>(op)) ++m.fsqrt;
  else if (op->getDialect() && op->getDialect()->getNamespace() == "math") ++m.ftrans; // exp, log, pow, sin, cos, tanh, ...
  else if (isa<arith::CmpFOp, arith::CmpIOp>(op)) ++m.fcmp;
  else if (isa<arith::SelectOp>(op)) ++m.select;
  else if (isa<arith::ExtFOp, arith::TruncFOp, arith::SIToFPOp, arith::UIToFPOp, arith::FPToSIOp, arith::FPToUIOp, arith::IndexCastOp,
               arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(op))
    ++m.casts;
  else if (op->getDialect() && op->getDialect()->getNamespace() == "arith" && !isa<arith::ConstantOp>(op)) ++m.intOps;
  for (Type t : op->getResultTypes())
    if (isa<FloatType>(t) && t.getIntOrFloatBitWidth() == 64) m.f64 = true;
}

} // namespace

KernelMetrics computeKernelMetrics(ParLoopOp loop, llvm::ArrayRef<int64_t> range) {
  KernelMetrics m;
  m.rank = loop.getRank();
  m.range.assign(range.begin(), range.end());
  m.points = 1;
  for (size_t d = 0; 2 * d + 1 < range.size(); ++d) m.points *= static_cast<double>(std::max<int64_t>(0, range[2 * d + 1] - range[2 * d]));
  m.scalars = static_cast<int64_t>(loop.getScalars().size());
  m.reductions = static_cast<int64_t>(loop->getNumResults());

  // Dat operands, deduplicated by value; accessor argument -> index into m.dats.
  llvm::DenseMap<Value, unsigned> datOf;
  llvm::DenseMap<Value, unsigned> accOf;
  for (unsigned i = 0; i < loop.getNumDats(); ++i) {
    Value dat = loop.getDats()[i];
    auto [it, fresh] = datOf.try_emplace(dat, m.dats.size());
    if (fresh) {
      DatMetrics d;
      auto t = cast<DatType>(dat.getType());
      d.elemBytes = t.getElementType().getIntOrFloatBitWidth() / 8;
      d.ncomp = t.getNcomp();
      d.radLo.assign(m.rank, 0);
      d.radHi.assign(m.rank, 0);
      d.operand = i;
      m.dats.push_back(d);
    }
    accOf[loop.getAccessorArg(i)] = it->second;
    AccessMode mode = loop.getAccess(i);
    DatMetrics &d = m.dats[it->second];
    if (mode != AccessMode::Write) d.reads = true; // rw, inc, min, max read the old value too
    if (mode != AccessMode::Read) d.writes = true;
    for (int64_t s : loop.getStencil(i).getStrides())
      if (s != 1) d.unbounded = true;
  }

  // Memory operations, arithmetic, control flow; program order for the liveness scan.
  std::vector<Operation *> order;
  llvm::DenseMap<Operation *, size_t> position;
  std::set<std::tuple<unsigned, std::vector<int64_t>, int64_t>> distinct;
  std::vector<std::set<std::pair<std::vector<int64_t>, int64_t>>> readPts(m.dats.size()), writePts(m.dats.size());
  loop.getBody().walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isa<YieldOp, scf::YieldOp>(op)) return;
    position[op] = order.size();
    order.push_back(op);
    int depth = 0;
    for (Operation *p = op->getParentOp(); p && p != loop.getOperation(); p = p->getParentOp())
      if (isa<scf::IfOp>(p)) ++depth;
    if (depth > 0) ++m.opsInIf;
    m.maxDepth = std::max<int64_t>(m.maxDepth, depth);
    if (!isa<arith::ConstantOp>(op)) ++m.ops;
    if (isa<scf::IfOp>(op)) ++m.ifs;
    if (auto r = dyn_cast<ReadOp>(op)) {
      auto it = accOf.find(r.getAcc());
      if (it == accOf.end()) return;
      DatMetrics &d = m.dats[it->second];
      std::vector<int64_t> off(r.getOffsets().begin(), r.getOffsets().end());
      ++m.loads;
      ++d.loads;
      distinct.insert({it->second, off, static_cast<int64_t>(r.getComp())});
      readPts[it->second].insert({off, static_cast<int64_t>(r.getComp())});
      for (unsigned k = 0; k < m.rank && k < off.size(); ++k) {
        d.radLo[k] = std::min(d.radLo[k], off[k]);
        d.radHi[k] = std::max(d.radHi[k], off[k]);
      }
      return;
    }
    if (auto r = dyn_cast<ReadDynOp>(op)) {
      auto it = accOf.find(r.getAcc());
      if (it == accOf.end()) return;
      ++m.loads;
      ++m.dynLoads;
      ++m.dats[it->second].loads;
      m.dats[it->second].dynamic = true;
      return;
    }
    if (auto w = dyn_cast<WriteOp>(op)) {
      auto it = accOf.find(w.getAcc());
      if (it == accOf.end()) return;
      ++m.stores;
      ++m.dats[it->second].stores;
      writePts[it->second].insert({std::vector<int64_t>(w.getOffsets().begin(), w.getOffsets().end()), static_cast<int64_t>(w.getComp())});
      return;
    }
    classify(op, m);
  });
  m.distinctLoads = static_cast<int64_t>(distinct.size());
  for (size_t i = 0; i < m.dats.size(); ++i) {
    m.dats[i].readPoints = static_cast<int64_t>(readPts[i].size());
    m.dats[i].writePoints = static_cast<int64_t>(writePts[i].size());
  }

  // Liveness: a value is live from its definition to its last use (a use inside a nested region counts at the position of
  // the op that holds it, at the top of that region's nest). Constants are not counted (immediates or rematerialised).
  auto scan = [&](bool hoistLoads, int64_t &maxValues, int64_t &maxWords) {
    std::vector<int64_t> delta(order.size() + 2, 0), deltaWords(order.size() + 2, 0);
    for (size_t p = 0; p < order.size(); ++p) {
      Operation *op = order[p];
      if (isa<arith::ConstantOp>(op)) continue;
      const bool load = isa<ReadOp, ReadDynOp>(op) && !isa<ReadDynOp>(op); // data-dependent loads wait for their offsets
      for (Value v : op->getResults()) {
        int64_t w = words(v.getType());
        if (w == 0 || v.use_empty()) continue;
        size_t last = p;
        for (Operation *user : v.getUsers()) {
          auto it = position.find(user);
          if (it != position.end()) last = std::max(last, it->second);
        }
        if (last == p) continue;
        size_t from = (hoistLoads && load) ? 0 : p + 1;
        delta[from] += 1;
        delta[last] -= 1;
        deltaWords[from] += w;
        deltaWords[last] -= w;
      }
    }
    int64_t live = 0, liveWords = 0;
    for (size_t p = 0; p <= order.size(); ++p) {
      live += delta[p];
      liveWords += deltaWords[p];
      maxValues = std::max(maxValues, live);
      maxWords = std::max(maxWords, liveWords);
    }
  };
  scan(false, m.maxLive, m.maxLiveWords);
  scan(true, m.maxLiveHoisted, m.maxLiveHoistedWords);
  return m;
}

std::string KernelMetrics::toJson() const {
  std::ostringstream os;
  os << "{\"rank\": " << rank << ", \"range\": [";
  for (size_t i = 0; i < range.size(); ++i) os << (i ? ", " : "") << range[i];
  os << "], \"points\": " << static_cast<int64_t>(points) << ", \"loads\": " << loads << ", \"distinct_loads\": " << distinctLoads
     << ", \"dyn_loads\": " << dynLoads << ", \"stores\": " << stores << ", \"fadd\": " << fadd << ", \"fmul\": " << fmul
     << ", \"fdiv\": " << fdiv << ", \"fsqrt\": " << fsqrt << ", \"ftrans\": " << ftrans << ", \"fcmp\": " << fcmp
     << ", \"select\": " << select << ", \"int_ops\": " << intOps << ", \"casts\": " << casts << ", \"ifs\": " << ifs
     << ", \"max_depth\": " << maxDepth << ", \"ops_in_if\": " << opsInIf << ", \"max_live\": " << maxLive
     << ", \"max_live_words\": " << maxLiveWords << ", \"max_live_hoisted\": " << maxLiveHoisted
     << ", \"max_live_hoisted_words\": " << maxLiveHoistedWords << ", \"reductions\": " << reductions << ", \"scalars\": " << scalars
     << ", \"ops\": " << ops << ", \"f64\": " << (f64 ? "true" : "false") << ", \"dats\": [";
  for (size_t i = 0; i < dats.size(); ++i) {
    const DatMetrics &d = dats[i];
    os << (i ? ", " : "") << "{\"bytes\": " << d.elemBytes << ", \"ncomp\": " << d.ncomp << ", \"r\": " << (d.reads ? 1 : 0)
       << ", \"w\": " << (d.writes ? 1 : 0) << ", \"dyn\": " << (d.dynamic ? 1 : 0) << ", \"unb\": " << (d.unbounded ? 1 : 0)
       << ", \"rpts\": " << d.readPoints << ", \"wpts\": " << d.writePoints << ", \"loads\": " << d.loads << ", \"stores\": " << d.stores
       << ", \"lo\": [";
    for (size_t k = 0; k < d.radLo.size(); ++k) os << (k ? ", " : "") << d.radLo[k];
    os << "], \"hi\": [";
    for (size_t k = 0; k < d.radHi.size(); ++k) os << (k ? ", " : "") << d.radHi[k];
    os << "]}";
  }
  os << "]}";
  return os.str();
}

} // namespace ops_mlir::ops
