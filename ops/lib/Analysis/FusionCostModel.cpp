#include "ops-mlir/Analysis/FusionCostModel.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>

namespace ops_mlir::ops {

namespace {

CostModelParams a100() {
  CostModelParams p;
  p.name = "a100";
  p.sms = 108;
  p.wave = 32;
  p.l2 = 40e6;
  p.peakBandwidth = 1555e9;
  p.flops64 = 9.7e12;
  p.flops32 = 19.5e12;
  // Calibrated on the unfused groups of CloverLeaf 2D/3D and TGV DP/SP (OPS_JIT_PROFILE, OPS_JIT_SYNC=1).
  p.launchUs = 10.269;
  p.latencyNs = 56.533;
  p.efficiency = 0.784;
  p.computeFactor = 3.356;
  p.reductionNs = 0.875;
  p.streamThreshold = 56.5;
  p.streamSlope = 0;
  p.streamFloor = 1;
  p.cacheFraction = 0.25;
  p.layerPower = 1;
  const double regs[5] = {3.2, 1.09, -0.03, 0.42, 3.84};
  std::copy(regs, regs + 5, p.regs);
  return p;
}

/// H100 PCIe 80 GB: the A100's calibration on the H100's machine constants (114 SMs, 50 MB L2, 2.0 TB/s, 26 / 51 TFLOP/s). Not
/// refitted: on the H100's own profiles (CloverLeaf 2D/3D, TGV DP/SP, eight plans each) it predicts the time per call of the fused
/// groups within 16% (median) and the sign of fused-versus-apart in 94% of the groups (98% weighted by the gain), as it does on the
/// A100.
CostModelParams h100() {
  CostModelParams p = a100();
  p.name = "h100";
  p.sms = 114;
  p.l2 = 50e6;
  p.peakBandwidth = 2000e9;
  p.flops64 = 26e12;
  p.flops32 = 51e12;
  return p;
}

CostModelParams mi250x() {
  CostModelParams p;
  p.name = "mi250x";
  p.amd = true;
  p.sms = 110;
  p.wave = 64;
  p.sector = 64;
  p.l2 = 8e6;
  p.peakBandwidth = 1638e9;
  p.flops64 = 23.9e12;
  p.flops32 = 23.9e12;
  // Calibrated on the unfused groups (64x2 blocks). The layer conditions fall off sharply past 3/4 of the L2 (DRAM traffic of
  // the TGV groups, TCC_EA counters); with that, the many-stream penalty fits to none.
  p.launchUs = 27.065;
  p.latencyNs = 50.232;
  p.efficiency = 0.498;
  p.computeFactor = 1.288;
  p.reductionNs = 1.286;
  p.streamThreshold = 19.689;
  p.streamSlope = 0;
  p.streamFloor = 1;
  p.pageStreams = true;
  p.cacheFraction = 0.75;
  p.layerPower = 3;
  const double regs[5] = {13.6, 2.53, -1.19, 2.10, -3.98};
  std::copy(regs, regs + 5, p.regs);
  return p;
}

/// One MI300A (a 6-XCD APU: 228 CUs, 4 MB of L2 per XCD, a 256 MB Infinity Cache, HBM3 at 5.3 TB/s). Calibrated on the unfused groups of
/// CloverLeaf 2D/3D and TGV DP/SP (7680^2, 384^3; the 128-byte L2 line is the access granularity); validated on the fused groups of
/// seven plans per case: the sign of fused-versus-apart is right for 94% of the groups (94% weighted by the gain), the time per call
/// within 26% (median). Unlike the MI250X, a stencil layer of a large fused group stays cached (the quarter of the Infinity Cache
/// counted here holds them: with an effective 2-6 MB as on the MI250X the decisions lose 2-3 points) and many concurrent streams cost
/// no bandwidth. The fitted bandwidth share (0.43 of the peak) is below what the largest kernels reach (about 3.2 TB/s of 5.3), so
/// large groups are over-predicted by about 1.4x.
CostModelParams mi300a() {
  CostModelParams p;
  p.name = "mi300a";
  p.amd = true;
  p.sms = 228;
  p.wave = 64;
  p.sector = 128;
  p.l2 = 256e6;
  p.peakBandwidth = 5300e9;
  p.flops64 = 61.3e12;
  p.flops32 = 122.6e12;
  p.launchUs = 12.436;
  p.latencyNs = 5;
  p.efficiency = 0.433;
  p.computeFactor = 3.439;
  p.reductionNs = 0.698;
  p.streamThreshold = 24.077;
  p.streamSlope = 0;
  p.streamFloor = 1;
  p.pageStreams = false;
  p.cacheFraction = 0.25;
  p.layerPower = 1;
  const double regs[5] = {15.836, 2.328, -1.148, 2.134, -4.537};
  std::copy(regs, regs + 5, p.regs);
  return p;
}

double flopsOf(const KernelMetrics &m) {
  return m.fadd + m.fmul + 8.0 * m.fdiv + 8.0 * m.fsqrt + 20.0 * m.ftrans + m.fcmp + m.select + 0.5 * m.intOps + 0.5 * m.casts;
}

std::vector<int64_t> extents(const KernelMetrics &m) {
  std::vector<int64_t> e;
  for (unsigned k = 0; k < m.rank && 2 * k + 1 < m.range.size(); ++k) e.push_back(std::max<int64_t>(0, m.range[2 * k + 1] - m.range[2 * k]));
  return e;
}

/// Bytes read and written per call and the concurrent address streams (model.py data_volume).
void dataVolume(const KernelMetrics &m, const CostModelParams &p, double &rd, double &wr, double &streams) {
  const std::vector<int64_t> ext = extents(m);
  const unsigned rank = m.rank;
  const double cache = p.l2 * p.cacheFraction;
  rd = wr = streams = 0;
  struct Read {
    double bytes;               ///< per point, the components read
    std::vector<int64_t> spans; ///< offsets read along each dimension
    double elem;                ///< bytes of one point (all components)
  };
  std::vector<Read> reads;
  for (const DatMetrics &d : m.dats) {
    if (d.unbounded) continue; // lines of a lower-dimensional dat
    if (d.reads && d.loads > 0) {
      const int64_t comps = std::max<int64_t>(1, std::min<int64_t>(d.ncomp, d.readPoints));
      Read r{static_cast<double>(d.elemBytes * comps), {}, static_cast<double>(d.elemBytes * d.ncomp)};
      for (unsigned k = 0; k < rank; ++k) {
        int64_t s = (k < d.radHi.size() ? d.radHi[k] - d.radLo[k] : 0) + 1;
        if (d.dynamic) s = std::max<int64_t>(s, 3);
        r.spans.push_back(s);
      }
      reads.push_back(std::move(r));
    }
    if (d.stores > 0) {
      wr += m.points * d.elemBytes * d.ncomp;
      streams += 1;
    }
  }
  // Layer conditions, innermost outer dimension first.
  std::vector<double> factor(reads.size(), 1.0);
  for (unsigned k = 1; k < rank; ++k) {
    double layer = 1;
    for (unsigned j = 0; j < k; ++j) layer *= std::max<double>(1, ext[j] + 4);
    double need = 0;
    for (const Read &r : reads) need += r.spans[k] * layer * r.elem;
    double fit = need > 0 ? std::min(1.0, cache / need) : 1.0;
    fit = std::pow(fit, p.layerPower);
    for (size_t i = 0; i < reads.size(); ++i) factor[i] *= 1 + (reads[i].spans[k] - 1) * (1 - fit);
  }
  const double xext = rank > 0 ? std::max<double>(1, ext[0]) : 1;
  auto sectors = [&](double eb) { return std::ceil(xext * eb / p.sector) * p.sector / (xext * eb); };
  for (size_t i = 0; i < reads.size(); ++i) {
    rd += m.points * reads[i].bytes * factor[i] * sectors(reads[i].elem);
    streams += (p.pageStreams && rank > 1) ? static_cast<double>(reads[i].spans[rank - 1]) : std::max(1.0, std::round(factor[i]));
  }
  wr *= sectors(m.f64 ? 8 : 4);
}

/// Resident warps (wavefronts) per SM (CU).
double occupancy(double regs, const CostModelParams &p) {
  if (p.amd) {
    regs = std::clamp(regs, 8.0, 512.0);
    const int64_t alloc = static_cast<int64_t>(std::ceil(regs / p.vgprUnit)) * p.vgprUnit;
    const int64_t perSimd = std::min<int64_t>(p.maxWavesSimd, p.vgprs / alloc);
    const int64_t wavesPerBlock = std::max<int64_t>(1, p.block / p.wave);
    return static_cast<double>((perSimd * p.simds) / wavesPerBlock * wavesPerBlock);
  }
  regs = std::clamp(regs, 16.0, 255.0);
  const int64_t alloc = static_cast<int64_t>(std::ceil(regs / 8)) * 8 * 32;
  const int64_t warpsPerBlock = std::max<int64_t>(1, p.block / 32);
  const int64_t blocks = std::min({p.maxBlocks, p.regfile / (alloc * warpsPerBlock), p.maxWarps / warpsPerBlock});
  return static_cast<double>(blocks * warpsPerBlock);
}

} // namespace

std::optional<CostModelParams> costModelByName(llvm::StringRef name) {
  if (name == "a100") return a100();
  if (name == "mi250x") return mi250x();
  if (name == "mi300a") return mi300a();
  if (name == "h100") return h100();
  return std::nullopt;
}

std::optional<CostModelParams> costModelForArch(llvm::StringRef arch) {
  if (arch.starts_with("sm_80")) return a100();
  if (arch.starts_with("sm_90")) return h100();
  if (arch.starts_with("gfx90a")) return mi250x();
  if (arch.starts_with("gfx942")) return mi300a();
  return std::nullopt;
}

double predictRegisters(const KernelMetrics &m, const CostModelParams &p) {
  const double r = p.regs[0] + p.regs[1] * m.maxLiveWords + p.regs[2] * static_cast<double>(m.dats.size()) + p.regs[3] * m.distinctLoads +
                   p.regs[4] * std::log1p(static_cast<double>(m.ops));
  return std::clamp(r, 8.0, p.amd ? 512.0 : 255.0);
}

double predictBytes(const KernelMetrics &m, const CostModelParams &p) {
  double rd, wr, streams;
  dataVolume(m, p, rd, wr, streams);
  return rd + wr;
}

double predictSeconds(const KernelMetrics &m, const CostModelParams &p) {
  double rd, wr, streams;
  dataVolume(m, p, rd, wr, streams);
  const std::vector<int64_t> ext = extents(m);
  const double warps = occupancy(predictRegisters(m, p), p);
  const double loads = std::clamp<double>(static_cast<double>(m.distinctLoads), 1, 32);
  const double elem = m.f64 ? 8 : 4;
  const double lanes = ext.empty() ? p.wave : std::min<double>(p.wave, std::max<double>(1, ext[0]));
  const double inflight = p.sms * warps * lanes * loads * elem;
  const double sf = p.streamFloor + (1 - p.streamFloor) / (1 + p.streamSlope * std::max(0.0, streams - p.streamThreshold));
  const double bw = std::min(p.peakBandwidth * p.efficiency * sf, inflight / (p.latencyNs * 1e-9));
  const double tmem = (rd + wr) / bw;
  const double tcomp = p.computeFactor * flopsOf(m) * m.points / (m.f64 ? p.flops64 : p.flops32);
  const double tred = static_cast<double>(m.reductions) * std::ceil(m.points / p.wave) * p.reductionNs * 1e-9;
  return p.launchUs * 1e-6 + std::max(tmem, tcomp) + tred;
}

KernelMetrics composeMetrics(llvm::ArrayRef<const KernelMetrics *> members, llvm::ArrayRef<std::vector<int>> datIds) {
  KernelMetrics out;
  if (members.empty()) return out;
  out.rank = members[0]->rank;
  out.range.assign(members[0]->range.begin(), members[0]->range.end());
  for (const KernelMetrics *m : members)
    for (size_t k = 0; k < out.range.size() && k < m->range.size(); ++k)
      out.range[k] = k % 2 == 0 ? std::min(out.range[k], m->range[k]) : std::max(out.range[k], m->range[k]);
  out.points = 1;
  for (unsigned k = 0; k < out.rank; ++k) out.points *= static_cast<double>(std::max<int64_t>(0, out.range[2 * k + 1] - out.range[2 * k]));
  int64_t forwarded = 0;
  std::map<int, DatMetrics> dats;
  std::vector<int> order; // first appearance
  std::set<int> written;
  for (size_t i = 0; i < members.size(); ++i) {
    const KernelMetrics &m = *members[i];
    out.f64 |= m.f64;
    out.fadd += m.fadd;
    out.fmul += m.fmul;
    out.fdiv += m.fdiv;
    out.fsqrt += m.fsqrt;
    out.ftrans += m.ftrans;
    out.fcmp += m.fcmp;
    out.select += m.select;
    out.intOps += m.intOps;
    out.casts += m.casts;
    out.ifs += m.ifs;
    out.reductions += m.reductions;
    out.scalars += m.scalars;
    out.dynLoads += m.dynLoads;
    out.ops += m.ops;
    out.maxLiveWords = std::max(out.maxLiveWords, m.maxLiveWords);
    out.maxLiveHoistedWords = std::max(out.maxLiveHoistedWords, m.maxLiveHoistedWords);
    for (size_t k = 0; k < m.dats.size(); ++k) {
      const DatMetrics &d = m.dats[k];
      const int id = k < datIds[i].size() ? datIds[i][k] : -1 - static_cast<int>(i * 1000 + k);
      auto [it, fresh] = dats.try_emplace(id);
      DatMetrics &c = it->second;
      if (fresh) {
        order.push_back(id);
        c.elemBytes = d.elemBytes;
        c.ncomp = d.ncomp;
        c.unbounded = d.unbounded;
        c.radLo.assign(out.rank, 0);
        c.radHi.assign(out.rank, 0);
      }
      bool local = true;
      for (unsigned j = 0; j < d.radLo.size(); ++j) local &= d.radLo[j] == 0 && d.radHi[j] == 0;
      if (d.reads && d.loads > 0) {
        if (written.count(id) && local && !d.dynamic) {
          forwarded += d.loads;
        } else {
          c.reads = true;
          c.loads += d.loads;
          c.readPoints = std::max(c.readPoints, d.readPoints);
          c.dynamic |= d.dynamic;
          for (unsigned j = 0; j < out.rank && j < d.radLo.size(); ++j) {
            c.radLo[j] = std::min(c.radLo[j], d.radLo[j]);
            c.radHi[j] = std::max(c.radHi[j], d.radHi[j]);
          }
        }
      }
      if (d.stores > 0) {
        c.writes = true;
        c.stores += d.stores;
        c.writePoints = std::max(c.writePoints, d.writePoints);
        written.insert(id);
      }
    }
  }
  for (int id : order) {
    const DatMetrics &c = dats[id];
    out.dats.push_back(c);
    out.loads += c.loads;
    out.distinctLoads += c.readPoints;
    out.stores += c.stores;
  }
  out.ops -= forwarded;
  out.maxLiveWords += forwarded * (out.f64 ? 2 : 1);
  return out;
}

} // namespace ops_mlir::ops
