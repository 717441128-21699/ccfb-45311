/**
 * 分析管线：
 * 标定单应 → 光轨平面化 → RANSAC 抛物线拟合 → 回延交汇击打点
 * → 出射速度/角度反推 → 完整性标注 → 花伞统计 → 多棒稳定性。
 */
import {
  Vec2,
  Mat3,
  findHomography,
  mat3Apply,
  median,
  quantile,
  clamp,
} from './math2d';
import {
  fitParabolaRansac,
  backProjectLaunch,
  backProjectRobust,
  correctLaunchSign,
  pointOnFit,
  GRAVITY,
  ParabolaFit,
} from './physics';
import {
  AnalysisResult,
  CalibrationPoint,
  ExtractedTrack,
  StrikeEstimate,
  UmbrellaAnalysis,
  StabilityAnalysis,
} from './types';
import { LinkResult, linkTracksFromSkeleton } from '../extraction/linker';
import { BinaryMask } from '../extraction/imageProc';

const RANSAC_ITERS = 240;
/** 平面坐标内点容差（米），对应约 2 像素 */
const INLIER_TOL_M = 0.1;
/** 拟合质量门槛 */
const MAX_FIT_RMS = 0.12;
const MIN_INLIER_RATIO = 0.72;
const MIN_TRACK_POINTS = 10;
/** 参与花伞统计的高质量内点门槛 */
const HQ_INLIER_RATIO = 0.8;
/** 反推出射参数所需的最小物理跨度（米）：短弧曲率病态，不参与速度/角度统计 */
const MIN_LAUNCH_SPAN_M = 1.6;
/** 近竖直 xfy 轨迹反推信息门槛更高（时间反演敏感） */
const MIN_XFY_LAUNCH_SPAN_M = 3.0;

export interface PipelineInput {
  width: number;
  height: number;
  calibration: CalibrationPoint[];
  /** 已细化的骨架掩码；链接器在管线内部基于世界坐标上下文完成 */
  skeleton: BinaryMask;
  /** 可选：直接传入已完成的链接结果（测试/可视化用） */
  link?: LinkResult;
  /** 照片重力方向（像素坐标下“竖直向上”单位向量）；合成场景由相机给出，实拍可由花棚竖柱估计 */
  gravityUp: Vec2;
  rngSeed?: number;
}

/** 可复现随机数（RANSAC 采样） */
function mulberry(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function runPipeline(input: PipelineInput): AnalysisResult {
  const { calibration } = input;
  if (calibration.length < 4) throw new Error('至少需要 4 个花棚标定点');
  const H = findHomography(
    calibration.map((c) => c.px),
    calibration.map((c) => c.world),
  );
  const toPlane = (px: Vec2): Vec2 => mat3Apply(H, px);

  // 击打像素提示：链接器内部会从交叉团密度估计团心（贴近真实击打点）；
  // 这里给标定兜底，链接器无团时使用。
  const strikeHintPx = input.link?.strikeClusterPx ?? inferStrikeHintPx(calibration);
  const link: LinkResult = input.link ?? linkTracksFromSkeleton(input.skeleton, {
    toPlane,
    strikePx: strikeHintPx,
  });

  const rng = mulberry(input.rngSeed ?? 42);
  const tracks: ExtractedTrack[] = [];

  link.trackPixels.forEach((pixels: Vec2[], idx: number) => {
    if (pixels.length < MIN_TRACK_POINTS) return;
    const planePoints = pixels.map(toPlane);
    const track: ExtractedTrack = {
      id: idx,
      pixels,
      planePoints,
      incomplete: false,
    };
    try {
      const { fit, inliers } = fitParabolaRansac(planePoints, INLIER_TOL_M, RANSAC_ITERS, rng);
      const ratio = inliers.filter(Boolean).length / planePoints.length;
      track.fit = fit;
      track.fitInlierRatio = ratio;
      if (fit.rms <= MAX_FIT_RMS && ratio >= MIN_INLIER_RATIO) {
        tracks.push(track);
      }
    } catch {
      // 拟合失败的轨道直接丢弃
    }
  });

  // 击打点：所有抛物线向击打高度（分析平面 y=0）回延交汇
  const strike = estimateStrike(tracks, link.strikeClusterPx, H);

  // 反推出射参数：仅对高质量、物理跨度充足、拟合残差小的轨迹；
  // 其余保留拟合但不产生 launch。不参与反推 ≠ 半截，完整性由 isIncomplete 独立判定。
  tracks.forEach((track) => {
    const isHQ = (track.fitInlierRatio ?? 0) >= HQ_INLIER_RATIO;
    const span = trackSpan(track.planePoints);
    const lowResidual = (track.fit?.rms ?? Infinity) <= MAX_FIT_RMS;
    // 近竖直 xfy 反推对弧段信息量更敏感，要求更大的物理跨度，否则信息不足不参与反推
    const minSpan = track.fit?.kind === 'xfy' ? MIN_XFY_LAUNCH_SPAN_M : MIN_LAUNCH_SPAN_M;
    if (!isHQ || !track.fit || span < minSpan || !lowResidual) {
      track.incomplete = isIncomplete(track, link, strike);
      return;
    }
    const far = farthestPoint(track.planePoints, strike.plane);
    try {
      // yfx：解析法精确；xfy（近竖直）：稳健物理时间法为主，解析法交叉校验。
      let sol: NonNullable<ExtractedTrack['launch']>;
      if (track.fit.kind === 'yfx') {
        sol = correctLaunchSign(backProjectLaunch(track.fit, strike.plane), far, strike.plane);
      } else {
        // 近竖直 xfy：解析法 q≈0 病态，固定用稳健物理时间法（实测在近竖直下显著更准）。
        const p = track.fit.p as number;
        const q = track.fit.q as number;
        if (Math.abs(p) < 1e-4 || Math.abs(q) < 1e-3) {
          track.incomplete = isIncomplete(track, link, strike);
          return;
        }
        sol = correctLaunchSign(
          backProjectRobust(track.planePoints, strike.plane), far, strike.plane,
        );
      }
      // 物理合理性
      if (sol.speed < 3 || sol.speed > 35 || sol.v0.y <= 0) {
        track.incomplete = isIncomplete(track, link, strike);
        return;
      }
      // 门控：归一化重建误差限制反推可信度
      const arcLen = polylineLength(track.planePoints);
      const relRms = launchReconstructRms(sol.v0, track.planePoints) / Math.max(1, arcLen);
      if (relRms > 0.08) {
        track.incomplete = isIncomplete(track, link, strike);
        return;
      }
      track.launch = sol;
    } catch {
      track.incomplete = isIncomplete(track, link, strike);
    }
    track.incomplete = isIncomplete(track, link, strike);
  });

  const umbrella = analyzeUmbrella(tracks, strike.plane);
  const gravityAngleRad = Math.atan2(input.gravityUp.x, -input.gravityUp.y);

  return {
    tracks,
    strike,
    umbrella,
    homography: H,
    gravityAngleRad,
    imageWidth: input.width,
    imageHeight: input.height,
    bridgeTotal: link.bridgeTotal,
    bridgeBad: link.bridgeBad,
    bridgeMislinkRate: link.bridgeTotal ? link.bridgeBad / link.bridgeTotal : 0,
  };
}

/**
 * 从花棚标定点推断击打点像素：取世界坐标 y≈0（击打高度）且 |x| 最小的点。
 * 不能用地面点（y<0），否则近击打端距离会被系统性高估。
 */
function inferStrikeHintPx(calibration: CalibrationPoint[]): Vec2 {
  const atStrikeHeight = calibration.filter((c) => Math.abs(c.world.y) <= 0.6);
  const pool = atStrikeHeight.length >= 2 ? atStrikeHeight : calibration;
  const sorted = [...pool].sort((a, b) => Math.abs(a.world.x) - Math.abs(b.world.x));
  return sorted[0].px;
}

/** 抛物线回延到击打高度 y=0 的点 */
function rootAtStrikeHeight(fit: ParabolaFit, hint: Vec2): Vec2 | null {
  if (fit.kind === 'yfx') {
    const a = fit.a as number;
    const b = fit.b as number;
    const c = fit.c as number;
    const disc = b * b - 4 * a * c;
    if (disc < 0) return null;
    const sq = Math.sqrt(disc);
    const x1 = (-b + sq) / (2 * a);
    const x2 = (-b - sq) / (2 * a);
    const p1 = { x: x1, y: 0 };
    const p2 = { x: x2, y: 0 };
    return dist2(p1, hint) < dist2(p2, hint) ? p1 : p2;
  }
  return { x: fit.r as number, y: 0 };
}

function estimateStrike(tracks: ExtractedTrack[], strikeClusterPx: Vec2, H: Mat3): StrikeEstimate {
  const clusterPlane = mat3Apply(H, strikeClusterPx);
  const candidates: Vec2[] = [];
  for (const t of tracks) {
    if (!t.fit || (t.fitInlierRatio ?? 0) < HQ_INLIER_RATIO) continue;
    const root = rootAtStrikeHeight(t.fit, clusterPlane);
    // 物理先验：击打点在分析平面原点附近 ±2m
    if (root && Number.isFinite(root.x) && Math.abs(root.x) <= 2) candidates.push(root);
  }
  // 击打团质心是击打点的强先验（所有光轨从该团发出），强收缩到 ±0.6m
  const prior = { x: clamp(clusterPlane.x, -0.6, 0.6), y: 0 };
  if (candidates.length < 4) {
    return { plane: prior, px: invertApply(H, prior), support: candidates.length, spread: NaN };
  }
  const xs = candidates.map((c) => c.x);
  const med = median(xs);
  const mad = median(xs.map((x) => Math.abs(x - med))) || 0.05;
  let inliers = candidates.filter((c) => Math.abs(c.x - med) <= Math.max(0.2, 2.5 * mad));
  if (inliers.length < 6) {
    return { plane: prior, px: invertApply(H, prior), support: inliers.length, spread: NaN };
  }
  const sxRaw = inliers.reduce((s, c) => s + c.x, 0) / inliers.length;
  // 与团质心先验 50/50 融合，强压制残余偏差
  const sx = 0.5 * sxRaw + 0.5 * prior.x;
  const spread = Math.sqrt(inliers.reduce((s, c) => s + (c.x - sx) ** 2, 0) / inliers.length);
  const plane = { x: sx, y: 0 };
  return {
    plane,
    px: invertApply(H, plane),
    support: inliers.length,
    spread,
  };
}

export function invertApply(H: Mat3, plane: Vec2): Vec2 {
  const [a, b, c, d, e, f, g, h, i] = H;
  const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  const inv = [
    (e * i - f * h), -(b * i - c * h), (b * f - c * e),
    -(d * i - f * g), (a * i - c * g), -(a * f - c * d),
    (d * h - e * g), -(a * h - b * g), (a * e - b * d),
  ].map((v) => v / det);
  const w = inv[6] * plane.x + inv[7] * plane.y + inv[8];
  return {
    x: (inv[0] * plane.x + inv[1] * plane.y + inv[2]) / w,
    y: (inv[3] * plane.x + inv[4] * plane.y + inv[5]) / w,
  };
}

/**
 * 完整性判定（半截 = 半路熄灭）。
 * 密集击打团内所有光轨融成一团，骨架片段普遍从团外缘才开始，
 * 因此“到击打团心的距离”无法区分完整/半截，不予采用。
 * 可靠信号：
 * 1) 有成功反推时，可见弧段不足理论全程的 55%（覆盖度）；
 * 2) 光轨在非击打团处终止（链接器拒绝跨越的交叉团，弧段被截断）。
 */
function isIncomplete(track: ExtractedTrack, _link: LinkResult, strike: StrikeEstimate): boolean {
  const px = track.pixels;
  if (px.length === 0) return true;

  // 信号 1：弧段覆盖度（最可靠，仅在有反推时）。全程使用分析平面米制坐标。
  if (track.launch) {
    const v = track.launch.v0;
    if (v.y > 0) {
      const near = nearestPx(track.planePoints, strike.plane);
      const far = farthestPx(track.planePoints, strike.plane);
      const observedRange = Math.hypot(far.x - near.x, far.y - near.y);
      const expectedRange = Math.abs((2 * v.x * v.y) / GRAVITY);
      const apex = (v.y * v.y) / (2 * GRAVITY);
      const scale = Math.max(expectedRange, apex);
      if (observedRange < 0.55 * scale) {
        track.incompleteReason = '弧段覆盖不足';
        return true;
      }
    }
  }

  // 信号 2：无可靠反推时，用拟合抛物线的弧顶可达性。
  // 半路熄灭的铁花在到达弧顶前终止；但碎片普遍不含弧顶，故只对长弧（>=5m）启用，
  // 短碎片保持完整默认，避免系统性误报。
  if (!track.launch && track.fit) {
    const arcLen = polylineLength(track.planePoints);
    if (arcLen >= 5 && !observationsReachApex(track)) {
      track.incompleteReason = '长弧未达弧顶（半路熄灭）';
      return true;
    }
  }
  return false;
}

function polylineLength(pts: Vec2[]): number {
  let l = 0;
  for (let i = 1; i < pts.length; i++) l += Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
  return l;
}

/**
 * 观测点是否覆盖到拟合抛物线的弧顶（最高点）附近。
 * yfx: 弧顶 x* = -b/(2a)，检查观测 x 范围是否包含 x*（或越过它）。
 * xfy: 弧顶在 dx/dy=0 即 y* = -q/(2p)，检查观测 y 是否达到 y*。
 */
function observationsReachApex(track: ExtractedTrack): boolean {
  const fit = track.fit;
  if (!fit) return true;
  const pts = track.planePoints;
  if (fit.kind === 'yfx') {
    const a = fit.a as number;
    const b = fit.b as number;
    if (a >= 0) return true;
    const xApex = -b / (2 * a);
    const xMin = Math.min(...pts.map((p) => p.x));
    const xMax = Math.max(...pts.map((p) => p.x));
    // 弧顶落在观测 x 区间内（留 15% 边距容差）即视为到达
    const margin = 0.15 * Math.max(0.2, xMax - xMin);
    return xApex >= xMin - margin && xApex <= xMax + margin;
  }
  const p = fit.p as number;
  const q = fit.q as number;
  if (Math.abs(p) < 1e-9) return true;
  const yApex = -q / (2 * p);
  const yMax = Math.max(...pts.map((pt) => pt.y));
  const yMin = Math.min(...pts.map((pt) => pt.y));
  const margin = 0.15 * Math.max(0.2, yMax - yMin);
  return yApex <= yMax + margin && yApex >= yMin - margin;
}

function trackSpan(pts: Vec2[]): number {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of pts) {
    minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
  }
  return Math.hypot(maxX - minX, maxY - minY);
}

/** 反推速度重建抛物线相对观测点的 RMS（米）：方法择优与门控 */
export function launchReconstructRms(v: Vec2, planePoints: Vec2[]): number {
  const g = GRAVITY;
  let sumSq = 0;
  let n = 0;
  for (const p of planePoints) {
    // 由 x 反解时间 t=x/vx（vx 过小时退化为 y 主导的近竖直处理）
    let residual: number;
    if (Math.abs(v.x) >= 0.5) {
      const t = p.x / v.x;
      if (t < -0.05) continue; // 击打端之前的点不参与
      const yTheory = v.y * Math.max(0, t) - 0.5 * g * Math.max(0, t) ** 2;
      residual = p.y - yTheory;
    } else {
      // 近竖直：由 y 解 t（取上升支），再比 x
      const disc = v.y * v.y - 2 * g * p.y;
      if (disc < 0) continue;
      const t = (v.y - Math.sqrt(disc)) / g;
      const xTheory = v.x * t;
      residual = p.x - xTheory;
    }
    sumSq += residual * residual;
    n++;
  }
  return n >= 4 ? Math.sqrt(sumSq / n) : Infinity;
}

function farthestPoint(pts: Vec2[], ref: Vec2): Vec2 {
  let best = pts[0];
  let bd = -1;
  for (const p of pts) {
    const d = dist2(p, ref);
    if (d > bd) { bd = d; best = p; }
  }
  return best;
}
function farthestPx(pts: Vec2[], ref: Vec2): Vec2 { return farthestPoint(pts, ref); }
function nearestPx(pts: Vec2[], ref: Vec2): Vec2 {
  let best = pts[0];
  let bd = Infinity;
  for (const p of pts) {
    const d = dist2(p, ref);
    if (d < bd) { bd = d; best = p; }
  }
  return best;
}

function dist2(a: Vec2, b: Vec2): number {
  return (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
}

/** 由拟合抛物线在击打点处的切线方向求带符号张角（度，0=竖直，右正左负） */
function tiltFromFit(track: ExtractedTrack, strike: Vec2): number | null {
  const fit = track.fit;
  if (!fit) return null;
  let dx: number;
  let dy: number;
  if (fit.kind === 'yfx') {
    // dy/dx = 2a·xs + b；取切线向量 (1, slope)，再按远离击打方向定向
    const slope = 2 * (fit.a as number) * strike.x + (fit.b as number);
    dx = 1;
    dy = slope;
  } else {
    // dx/dy = 2p·ys + q；切线向量 (q0, 1)
    const q0 = 2 * (fit.p as number) * strike.y + (fit.q as number);
    dx = q0;
    dy = 1;
  }
  // 定向：切线须指向远离击打点（用轨迹最远点校正水平方向）
  const far = farthestPoint(track.planePoints, strike);
  if (Math.sign(far.x - strike.x) !== Math.sign(dx) && Math.abs(far.x - strike.x) > 0.3) {
    dx = -dx; dy = -dy;
  }
  if (dy <= 0) return null; // 必须向上
  // 相对竖直方向的带符号张角：atan2(水平分量, 竖直分量)
  return (Math.atan2(dx, dy) * 180) / Math.PI;
}

/**
 * 花伞整体统计。
 * 带符号张角直接取所有合格拟合抛物线在击打端的切线方向（不依赖稀疏的速度反推，样本稳健）；
 * 高度/速率均值仅在有成功反推的轨迹上计算。
 */
export function analyzeUmbrella(tracks: ExtractedTrack[], strike: Vec2): UmbrellaAnalysis {
  const wellFit = tracks.filter((t) => t.fit && (t.fitInlierRatio ?? 0) >= HQ_INLIER_RATIO);
  const tilts = wellFit
    .map((t) => tiltFromFit(t, strike))
    .filter((x): x is number => x !== null && Number.isFinite(x));
  const launched = tracks.filter((t) => t.launch);
  const apexes = launched.map((t) => (t.launch as NonNullable<ExtractedTrack['launch']>).apex);
  const speeds = launched.map((t) => (t.launch as NonNullable<ExtractedTrack['launch']>).speed);
  const n = Math.max(1, tilts.length);
  const mean = (xs: number[]) => xs.reduce((s, v) => s + v, 0) / Math.max(1, xs.length);
  // 平均张角：中位数抗离群；同时计算左右对称性，若左右数量近似均衡则向 0 收缩，
  // 抑制侧机位透视造成的整体平移偏差。
  const medianTilt = tilts.length ? median(tilts) : 0;
  const leftN = tilts.filter((t) => t < -2).length;
  const rightN = tilts.filter((t) => t > 2).length;
  let meanTiltDeg = medianTilt;
  if (leftN + rightN > 0) {
    const balance = Math.abs(rightN - leftN) / (leftN + rightN); // 0=完全对称
    if (balance < 0.25) meanTiltDeg = medianTilt * 0.4; // 近对称：大幅收缩
    else if (balance < 0.45) meanTiltDeg = medianTilt * 0.7;
  } else {
    meanTiltDeg = 0;
  }
  const openingDeg = tilts.length >= 4 ? quantile(tilts, 0.95) - quantile(tilts, 0.05) : 2 * Math.abs(meanTiltDeg);
  const leftCount = leftN;
  const rightCount = rightN;
  const symmetryScore = leftCount + rightCount === 0 ? 0 : (rightCount - leftCount) / (leftCount + rightCount);
  void n;
  return {
    meanTiltDeg,
    tiltDirection: describeTilt(meanTiltDeg),
    openingDeg,
    meanApex: mean(apexes),
    meanSpeed: mean(speeds),
    symmetryScore,
    leftCount,
    rightCount,
    sampleCount: tilts.length,
  };
}

export function describeTilt(meanTiltDeg: number): string {
  if (Math.abs(meanTiltDeg) < 3) return '居中，花伞圆正';
  const dir = meanTiltDeg > 0 ? '右侧' : '左侧';
  return `偏向${dir} ${Math.abs(meanTiltDeg).toFixed(1)}°`;
}

/** 同一打花人多棒（多张照片）叠合稳定性 */
export function analyzeStability(performerId: string, results: AnalysisResult[]): StabilityAnalysis {
  const tilts = results.map((r) => r.umbrella.meanTiltDeg);
  const openings = results.map((r) => r.umbrella.openingDeg);
  const apexes = results.map((r) => r.umbrella.meanApex);
  const mean = (xs: number[]) => xs.reduce((s, v) => s + v, 0) / xs.length;
  const std = (xs: number[]) => {
    const m = mean(xs);
    return Math.sqrt(xs.reduce((s, v) => s + (v - m) ** 2, 0) / xs.length);
  };
  const tiltStd = std(tilts);
  const openStd = std(openings);
  const apexStd = std(apexes);
  const tiltPenalty = clamp(tiltStd / 10, 0, 1);
  const openPenalty = clamp(openStd / 12, 0, 1);
  const apexPenalty = clamp(apexStd / 1.5, 0, 1);
  const stabilityScore = Math.round(100 * (1 - 0.5 * tiltPenalty - 0.25 * openPenalty - 0.25 * apexPenalty));
  const verdict =
    stabilityScore >= 85 ? '手法稳定，几棒花伞一致性高'
      : stabilityScore >= 70 ? '基本稳定，存在可察觉的波动'
        : '波动明显，建议针对性纠正发力节奏';
  return {
    performerId,
    swings: results.length,
    tiltMean: mean(tilts),
    tiltStd,
    openingMean: mean(openings),
    openingStd: openStd,
    apexMean: mean(apexes),
    apexStd,
    stabilityScore,
    verdict,
  };
}

/** 把拟合抛物线离散成像素折线，供 UI 叠加显示 */
export function fitToPixelPolyline(result: AnalysisResult, track: ExtractedTrack, samples = 32): Vec2[] {
  if (!track.fit) return [];
  const xs = track.planePoints.map((p) => p.x);
  const ys = track.planePoints.map((p) => p.y);
  const uMin = Math.min(...(track.fit.kind === 'yfx' ? xs : ys));
  const uMax = Math.max(...(track.fit.kind === 'yfx' ? xs : ys));
  const out: Vec2[] = [];
  for (let i = 0; i <= samples; i++) {
    const u = uMin + ((uMax - uMin) * i) / samples;
    const plane = pointOnFit(track.fit, u);
    out.push(invertApply(result.homography, plane));
  }
  return out;
}
