//===- FusionCostModelTest.cpp - composition of measures and the predicted time ----------------------------------===//

#include "ops-mlir/Analysis/FusionCostModel.h"

#include "opdsl/Testing/TestHarness.h"

using namespace ops_mlir::ops;

namespace {

DatMetrics dat(bool reads, bool writes, int64_t lo = 0, int64_t hi = 0) {
  DatMetrics d;
  d.elemBytes = 8;
  d.reads = reads;
  d.writes = writes;
  d.loads = reads ? 1 + (hi - lo) : 0;
  d.readPoints = d.loads;
  d.stores = writes ? 1 : 0;
  d.writePoints = d.stores;
  d.radLo = {lo, 0};
  d.radHi = {hi, 0};
  return d;
}

/// A 2-D loop over n x n points.
KernelMetrics loop(std::vector<DatMetrics> dats, int64_t n) {
  KernelMetrics m;
  m.rank = 2;
  m.range = {0, n, 0, n};
  m.points = static_cast<double>(n) * n;
  m.dats = std::move(dats);
  for (const DatMetrics &d : m.dats) {
    m.loads += d.loads;
    m.distinctLoads += d.readPoints;
    m.stores += d.stores;
  }
  m.fadd = 1;
  m.ops = 4;
  m.maxLiveWords = 4;
  m.f64 = true;
  return m;
}

} // namespace

OPDSL_TEST(FusionCostModel, ComposeForwardsAndMergesDats) {
  // b = f(a); c = g(b[0], a[-1..1]): b is forwarded, a merged with the union of the stencils, three dats.
  KernelMetrics p = loop({dat(true, false), dat(false, true)}, 64);
  KernelMetrics q = loop({dat(true, false), dat(true, false, -1, 1), dat(false, true)}, 64);
  std::vector<std::vector<int>> ids = {{1, 2}, {2, 1, 3}};
  KernelMetrics g = composeMetrics({&p, &q}, ids);
  OPDSL_EXPECT_EQ(g.dats.size(), size_t(3));
  OPDSL_EXPECT_EQ(g.dats[0].radLo[0], int64_t(-1)); // a, first seen in p
  OPDSL_EXPECT_EQ(g.dats[0].radHi[0], int64_t(1));
  OPDSL_EXPECT(!g.dats[1].reads);                    // b: written, its zero-offset read forwarded
  OPDSL_EXPECT_EQ(g.stores, int64_t(2));
  OPDSL_EXPECT_EQ(g.ops, p.ops + q.ops - 1);
  OPDSL_EXPECT_EQ(g.maxLiveWords, int64_t(4 + 2));
}

OPDSL_TEST(FusionCostModel, ForwardingPaysUnrelatedDoesNot) {
  for (const char *name : {"a100", "h100", "mi250x", "mi300a"}) {
    CostModelParams cm = *costModelByName(name);
    const int64_t n = 4096;
    KernelMetrics p = loop({dat(true, false), dat(false, true)}, n);
    KernelMetrics q = loop({dat(true, false), dat(false, true)}, n);
    const double apart = predictSeconds(p, cm) + predictSeconds(q, cm);
    // q reads what p writes: one stream less of four.
    KernelMetrics chained = composeMetrics({&p, &q}, {{1, 2}, {2, 3}});
    OPDSL_EXPECT(predictSeconds(chained, cm) < 0.9 * apart);
    // nothing shared: the same bytes, one launch less.
    KernelMetrics unrelated = composeMetrics({&p, &q}, {{1, 2}, {3, 4}});
    OPDSL_EXPECT(predictSeconds(unrelated, cm) > 0.95 * apart);
    OPDSL_EXPECT(predictBytes(unrelated, cm) >= predictBytes(p, cm) + predictBytes(q, cm) - 1);
  }
  OPDSL_EXPECT(!costModelByName("v100"));
  OPDSL_EXPECT_EQ(costModelForArch("gfx90a")->name, std::string("mi250x"));
  OPDSL_EXPECT_EQ(costModelForArch("gfx942")->name, std::string("mi300a"));
  OPDSL_EXPECT_EQ(costModelForArch("sm_80")->name, std::string("a100"));
  OPDSL_EXPECT_EQ(costModelForArch("sm_90")->name, std::string("h100"));
  OPDSL_EXPECT(!costModelForArch("sm_70"));
}
