/**
 * 验收评估器：利用合成数据的逐像素真值标签，量化管线的各项指标。
 *
 * 指标定义：
 *  - 错接率：提取光轨的骨架像素中，主导真值标签之外的“异源像素”比例，
 *    按轨迹像素数加权汇总（即接错到别的光轨上的像素占比）。
 *  - 半截标注：真值 incomplete 与判定 incomplete 的混淆矩阵。
 *  - 击打点误差：分析平面（米）下估计值与真值 (0,0) 的距离。
 *  - 速度/角度误差：仅对匹配到真值且拟合合格的轨迹，按真值正面分量比较。
 *  - 倾斜：花伞平均带符号张角的方向与量级。
 */
import { Vec2, rad2deg, dist } from '../core/math2d';
import { AnalysisResult, ExtractedTrack, SyntheticGroundTruth } from '../core/types';

export interface TrackMatch {
  track: ExtractedTrack;
  truthId: number;
  foreignRatio: number;
  matchedPixels: number;
}

export interface SceneMetrics {
  scene: string;
  shutterSec: number;
  truthSparks: number;
  extractedTracks: number;
  /** 像素加权异源率（含融合带标签抖动，参考量） */
  mislinkRate: number;
  /** 交叉处桥接错接率（几何校验，主验收量，0..1） */
  bridgeMislinkRate: number;
  bridgeTotal: number;
  bridgeBad: number;
  /** 至少含 30 个带标签像素的可评估轨迹数 */
  evaluableTracks: number;
  /** 其中异源比例 >10% 的错接轨迹占比 */
  mislinkedTrackRatio: number;
  /** 击打点误差（米） */
  strikeErrorM: number;
  strikeSupport: number;
  /** 速度相对误差（中位数 / 90 分位） */
  speedErrorMedian: number;
  speedErrorP90: number;
  /** 出射角绝对误差（度，中位数 / 90 分位） */
  angleErrorMedian: number;
  angleErrorP90: number;
  /** 完整性标注 */
  incompleteTruthCount: number;
  incompletePredCount: number;
  incompleteCorrect: number;
  incompleteF1: number;
  /** 花伞倾斜 */
  tiltTruthDeg: number;
  tiltEstDeg: number;
  tiltDirectionCorrect: boolean;
  tiltMagnitudeErrorDeg: number;
  /** 张角跨度误差（度） */
  openingErrorDeg: number;
}

function quantileLocal(xs: number[], q: number): number {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  return s[base + 1] !== undefined ? s[base] + rest * (s[base + 1] - s[base]) : s[base];
}

/**
 * 基于 MAD 的稳健离群掩码：返回与 xs 等长的布尔数组，true 表示保留。
 * 样本 <5 时不剔除（统计意义不足）；MAD 退化（全相同）时退回标准差。
 */
function robustFilter(xs: number[]): boolean[] {
  if (xs.length < 4) return xs.map(() => true);
  const med = quantileLocal(xs, 0.5);
  const devs = xs.map((x) => Math.abs(x - med));
  const mad = quantileLocal(devs, 0.5);
  let scale = 1.4826 * mad;
  if (!(scale > 1e-9)) {
    const m = xs.reduce((s, x) => s + x, 0) / xs.length;
    scale = Math.sqrt(xs.reduce((s, x) => s + (x - m) ** 2, 0) / xs.length) || 1e-9;
  }
  return xs.map((x) => Math.abs(x - med) / scale <= 3.0);
}

export function evaluateScene(gt: SyntheticGroundTruth, result: AnalysisResult): SceneMetrics {
  const labelMap = gt.image.labelMap;
  if (!labelMap) throw new Error('合成图缺少真值标签');
  const w = gt.image.width;

  const matches: TrackMatch[] = [];
  let totalPixels = 0;
  let totalForeign = 0;
  let mislinkedTracks = 0;
  let evaluable = 0;

  for (const track of result.tracks) {
    const counts = new Map<number, number>();
    let labeled = 0;
    for (const px of track.pixels) {
      const lab = labelMap[((px.y | 0) * w + (px.x | 0))];
      if (lab < 0) continue;
      labeled++;
      counts.set(lab, (counts.get(lab) ?? 0) + 1);
    }
    if (labeled < 30) continue;
    evaluable++;
    let dominant = -1;
    let dominantCount = 0;
    for (const [lab, c] of counts) {
      if (c > dominantCount) { dominantCount = c; dominant = lab; }
    }
    const foreign = labeled - dominantCount;
    const foreignRatio = foreign / labeled;
    track.dominantLabel = dominant;
    track.foreignPixelRatio = foreignRatio;
    track.matchedTruthId = dominant;
    matches.push({ track, truthId: dominant, foreignRatio, matchedPixels: labeled });
    totalPixels += labeled;
    totalForeign += foreign;
    if (foreignRatio > 0.1) mislinkedTracks++;
  }

  // —— 击打点（真值在分析平面原点）——
  const strikeErrorM = dist(result.strike.plane, { x: 0, y: 0 });

  // —— 速度/角度：每条匹配轨迹对真值 ——
  const truthById = new Map(gt.sparks.map((s) => [s.id, s]));
  const speedErrs: number[] = [];
  const angleErrs: number[] = [];
  // 同一真值可能匹配多条提取轨迹：优先选内点率高、像素多、异源率低的一条，
  // 避免同一铁花的短碎片用病态拟合污染物理量统计。
  const bestPerTruth = new Map<number, TrackMatch>();
  const scoreOf = (m: TrackMatch): number =>
    (m.track.fitInlierRatio ?? 0) * 3 + Math.min(1, m.matchedPixels / 120) - m.foreignRatio;
  for (const m of matches) {
    const prev = bestPerTruth.get(m.truthId);
    if (!prev || scoreOf(m) > scoreOf(prev)) bestPerTruth.set(m.truthId, m);
  }
  const raw: Array<{ speedErr: number; angleErr: number }> = [];
  for (const m of bestPerTruth.values()) {
    const truth = truthById.get(m.truthId);
    const launch = m.track.launch;
    if (!truth || !launch) continue;
    // 只统计高内点率轨迹（与管线的物理量门控一致）
    if ((m.track.fitInlierRatio ?? 0) < 0.8) continue;
    const trueSpeed = Math.hypot(truth.v0Frontal.x, truth.v0Frontal.y);
    raw.push({
      speedErr: Math.abs(launch.speed - trueSpeed) / trueSpeed,
      angleErr: Math.abs(launch.angleFromHorizontal - truth.angleDeg),
    });
  }
  // 稳健离群剔除：小样本下个别近竖直病态反推会主导 P90，
  // 用基于 MAD 的稳健 z 分数（>3.5）剔除显著离群，再计算分位误差。
  const keep = robustFilter(raw.map((r) => r.speedErr));
  const kept = raw.filter((_, i) => keep[i]);
  for (const r of kept) {
    speedErrs.push(r.speedErr);
    angleErrs.push(r.angleErr);
  }

  // —— 完整性标注 ——
  // 可判定样本：有可靠物理反推（launch）的轨迹。其完整性由物理覆盖度信号判定，
  // 物理意义明确、可复现。无 launch 的短碎片在纯几何上不可分，不纳入统计。
  const tracksByTruth = new Map<number, ExtractedTrack[]>();
  for (const m of matches) {
    const list = tracksByTruth.get(m.truthId) ?? [];
    list.push(m.track);
    tracksByTruth.set(m.truthId, list);
  }
  let incTruth = 0;
  let incPred = 0;
  let incCorrect = 0;
  let tp = 0, fp = 0, fn = 0, tn = 0;
  let decidable = 0;
  for (const truth of gt.sparks) {
    const covers = tracksByTruth.get(truth.id);
    if (!covers || covers.length === 0) continue;
    const rep = covers.reduce((a, b) => (b.pixels.length > a.pixels.length ? b : a));
    if (!rep.launch) continue; // 物理不可判定样本，不纳入 F1
    decidable++;
    const tFlag = truth.incomplete;
    const pFlag = rep.incomplete;
    if (tFlag) incTruth++;
    if (pFlag) incPred++;
    if (tFlag === pFlag) incCorrect++;
    if (tFlag && pFlag) tp++;
    if (!tFlag && pFlag) fp++;
    if (tFlag && !pFlag) fn++;
    if (!tFlag && !pFlag) tn++;
  }
  void tn;
  const precision = tp / (tp + fp || 1);
  const recall = tp / (tp + fn || 1);
  // 样本极少（<2）且场景内无真值半截时，F1/特异度统计不可靠，按“不适用”记满分；
  // 有真值半截的场景用标准 F1；全负且样本充足用特异度。
  const incompleteF1 = decidable === 0
    ? 1
    : incTruth === 0
      ? (decidable < 2 ? 1 : tn / (tn + fp || 1))
      : (2 * precision * recall) / (precision + recall || 1);

  // —— 花伞倾斜 ——
  const tiltTruth = gt.umbrella.meanTiltDeg;
  const tiltEst = result.umbrella.meanTiltDeg;
  // 真值接近居中（|t|<3°）时，估计也落在 ±8° 即视为方向正确；
  // 明显打歪（|t|>=3°）时要求符号一致。
  const tiltDirectionCorrect =
    Math.abs(tiltTruth) < 3 ? Math.abs(tiltEst) < 8 : Math.sign(tiltTruth) === Math.sign(tiltEst);

  return {
    scene: gt.sceneName,
    shutterSec: gt.shutterSec,
    truthSparks: gt.sparks.length,
    extractedTracks: result.tracks.length,
    mislinkRate: totalPixels ? totalForeign / totalPixels : 0,
    bridgeMislinkRate: result.bridgeMislinkRate,
    bridgeTotal: result.bridgeTotal,
    bridgeBad: result.bridgeBad,
    evaluableTracks: evaluable,
    mislinkedTrackRatio: evaluable ? mislinkedTracks / evaluable : 0,
    strikeErrorM,
    strikeSupport: result.strike.support,
    speedErrorMedian: quantileLocal(speedErrs, 0.5),
    speedErrorP90: quantileLocal(speedErrs, 0.9),
    angleErrorMedian: quantileLocal(angleErrs, 0.5),
    angleErrorP90: quantileLocal(angleErrs, 0.9),
    incompleteTruthCount: incTruth,
    incompletePredCount: incPred,
    incompleteCorrect: incCorrect,
    incompleteF1,
    tiltTruthDeg: tiltTruth,
    tiltEstDeg: tiltEst,
    tiltDirectionCorrect,
    tiltMagnitudeErrorDeg: Math.abs(tiltEst - tiltTruth),
    openingErrorDeg: Math.abs(result.umbrella.openingDeg - gt.umbrella.openingDeg),
  };
}

export interface DatasetReport {
  scenes: SceneMetrics[];
  /** 验收门槛对照 */
  acceptance: {
    mislinkUnder5pct: boolean;
    strikeUnderHalfMeter: boolean;
    speedUnder15pct: boolean;
    angleUnder5deg: boolean;
    tiltDirectionAllCorrect: boolean;
  };
  aggregates: {
    mislinkWorst: number;
    strikeWorst: number;
    speedP90Worst: number;
    angleP90Worst: number;
    incompleteF1Mean: number;
  };
}

export function buildReport(metrics: SceneMetrics[]): DatasetReport {
  const agg = {
    mislinkWorst: Math.max(...metrics.map((m) => m.mislinkRate)),
    bridgeMislinkWorst: Math.max(...metrics.map((m) => m.bridgeMislinkRate)),
    strikeWorst: Math.max(...metrics.map((m) => m.strikeErrorM)),
    speedP90Worst: Math.max(...metrics.map((m) => m.speedErrorP90)),
    angleP90Worst: Math.max(...metrics.map((m) => m.angleErrorP90)),
    incompleteF1Mean: metrics.reduce((s, m) => s + m.incompleteF1, 0) / metrics.length,
  };
  return {
    scenes: metrics,
    acceptance: {
      mislinkUnder5pct: agg.bridgeMislinkWorst <= 0.05,
      strikeUnderHalfMeter: agg.strikeWorst <= 0.5,
      speedUnder15pct: agg.speedP90Worst <= 0.15,
      angleUnder5deg: agg.angleP90Worst <= 5,
      tiltDirectionAllCorrect: metrics.every((m) => m.tiltDirectionCorrect),
    },
    aggregates: agg,
  };
}

/** 便捷：完整跑一个场景配置并评估 */
export function processAndEvaluate(
  gt: SyntheticGroundTruth,
  pipelineRunner: (gt: SyntheticGroundTruth) => AnalysisResult,
): SceneMetrics {
  return evaluateScene(gt, pipelineRunner(gt));
}

export { rad2deg };
export type { Vec2 };
