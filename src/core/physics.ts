/**
 * 抛体运动模型（世界坐标，单位米；y 轴竖直向上，重力沿 -y）。
 * 用于合成数据正演，以及从拟合抛物线反推出射速度、角度、最高点。
 */
import { Vec2, clamp } from './math2d';

export const GRAVITY = 9.8;

export interface ProjectileState {
  /** 相对击打点的位移（米） */
  p: Vec2;
  /** 速度（米/秒） */
  v: Vec2;
}

/** 给定初速度，求 t 时刻的位置/速度（相对击打点，击打点 t=0 位于原点） */
export function projectileAt(v0: Vec2, t: number, g = GRAVITY): ProjectileState {
  return {
    p: { x: v0.x * t, y: v0.y * t - 0.5 * g * t * t },
    v: { x: v0.x, y: v0.y - g * t },
  };
}

/** 从角度（相对水平面，度）和速率构造初速度 */
export function launchVelocity(speed: number, angleDeg: number): Vec2 {
  const a = (angleDeg * Math.PI) / 180;
  return { x: speed * Math.cos(a), y: speed * Math.sin(a) };
}

/** 回到击打高度的飞行时间 */
export function flightTime(v0: Vec2, g = GRAVITY): number {
  return (2 * v0.y) / g;
}

/** 最高点（相对击打点，米） */
export function apexHeight(v0: Vec2, g = GRAVITY): number {
  return (v0.y * v0.y) / (2 * g);
}

/** 落回击打高度时的水平射程 */
export function horizontalRange(v0: Vec2, g = GRAVITY): number {
  return (2 * v0.x * v0.y) / g;
}

/**
 * 抛物线拟合结果。分析平面为米制、y 轴向上。
 * 主形式 y = a x² + b x + c；近竖直轨迹改用 x = p y² + q y + r。
 */
export interface ParabolaFit {
  kind: 'yfx' | 'xfy';
  /** y=f(x) 系数 */
  a?: number;
  b?: number;
  c?: number;
  /** x=g(y) 系数 */
  p?: number;
  q?: number;
  r?: number;
  /** 拟合残差（米，RMS） */
  rms: number;
  /** 用于拟合的点数 */
  n: number;
}

export function evalFit(fit: ParabolaFit, x: number, y: number): number {
  if (fit.kind === 'yfx') return y - ((fit.a as number) * x * x + (fit.b as number) * x + (fit.c as number));
  return x - ((fit.p as number) * y * y + (fit.q as number) * y + (fit.r as number));
}

export function pointOnFit(fit: ParabolaFit, u: number): Vec2 {
  if (fit.kind === 'yfx') return { x: u, y: (fit.a as number) * u * u + (fit.b as number) * u + (fit.c as number) };
  return { x: (fit.p as number) * u * u + (fit.q as number) * u + (fit.r as number), y: u };
}

/** 最小二乘抛物线拟合（两种主方向都拟合，选归一化残差更小者），points 为分析平面（米，y 向上）坐标 */
export function fitParabolaLSQ(points: Vec2[]): ParabolaFit {
  if (points.length < 3) throw new Error('抛物线拟合至少需要 3 个点');
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of points) {
    minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
  }
  const spanX = maxX - minX;
  const spanY = maxY - minY;

  // y = f(x)
  const Ay = points.map((p) => [p.x * p.x, p.x, 1]);
  const [a, b, c] = lstsqSafe(Ay, points.map((p) => p.y));
  const rmsY = Math.sqrt(mean(points.map((p) => {
    const d = p.y - (a * p.x * p.x + b * p.x + c);
    return d * d;
  }))) / Math.max(1e-6, spanY);

  // x = g(y)
  const Ax = points.map((p) => [p.y * p.y, p.y, 1]);
  const [p, q, r] = lstsqSafe(Ax, points.map((pt) => pt.x));
  const rmsX = Math.sqrt(mean(points.map((pt) => {
    const d = pt.x - (p * pt.y * pt.y + q * pt.y + r);
    return d * d;
  }))) / Math.max(1e-6, spanX);

  if (rmsY <= rmsX) {
    return {
      kind: 'yfx', a, b, c,
      rms: rmsY * spanY, n: points.length,
    };
  }
  return {
    kind: 'xfy', p, q, r,
    rms: rmsX * spanX, n: points.length,
  };
}

function lstsqSafe(A: number[][], b: number[]): number[] {
  // 小矩阵直接用正规方程 + 高斯消元（2 或 3 列，数值稳定足够）
  const n = A[0].length;
  const AtA: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  const Atb = new Array<number>(n).fill(0);
  for (let i = 0; i < A.length; i++) {
    for (let j = 0; j < n; j++) {
      Atb[j] += A[i][j] * b[i];
      for (let k = 0; k < n; k++) AtA[j][k] += A[i][j] * A[i][k];
    }
  }
  // 加微小岭回归防止共线奇异
  for (let j = 0; j < n; j++) AtA[j][j] += 1e-12 * Math.max(1, Math.abs(AtA[j][j]));
  return gaussianSolve(AtA, Atb);
}

function gaussianSolve(M: number[][], rhs: number[]): number[] {
  const n = M.length;
  const A = M.map((row, i) => [...row, rhs[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
    [A[col], A[piv]] = [A[piv], A[col]];
    if (Math.abs(A[col][col]) < 1e-15) throw new Error('拟合矩阵奇异');
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = A[r][col] / A[col][col];
      for (let c = col; c <= n; c++) A[r][c] -= f * A[col][c];
    }
  }
  return A.map((row: number[], i: number) => row[n] / row[i]);
}

function mean(xs: number[]): number {
  return xs.reduce((s, v) => s + v, 0) / xs.length;
}

/**
 * RANSAC 抛物线拟合。
 * @param inlierTol 内点容差（米）
 */
export function fitParabolaRansac(
  points: Vec2[],
  inlierTol: number,
  iterations: number,
  rng: () => number = Math.random,
): { fit: ParabolaFit; inliers: boolean[] } {
  if (points.length < 3) throw new Error('RANSAC 至少需要 3 个点');
  let best: { fit: ParabolaFit; inliers: boolean[]; count: number } | null = null;
  const n = points.length;
  const sampleCount = Math.min(iterations, Math.max(20, n * 4));
  for (let it = 0; it < sampleCount; it++) {
    const i0 = Math.floor(rng() * n);
    const i1 = Math.floor(rng() * n);
    const i2 = Math.floor(rng() * n);
    if (i0 === i1 || i1 === i2 || i0 === i2) continue;
    let candidate: ParabolaFit;
    try {
      candidate = fitParabolaLSQ([points[i0], points[i1], points[i2]]);
    } catch {
      continue;
    }
    const inliers = points.map((pt) => Math.abs(evalFit(candidate, pt.x, pt.y)) <= inlierTol);
    const count = inliers.filter(Boolean).length;
    if (!best || count > best.count) best = { fit: candidate, inliers, count };
  }
  if (!best) throw new Error('RANSAC 失败');
  const inlierPts = points.filter((_, i) => best!.inliers[i]);
  const fit = inlierPts.length >= 3 ? fitParabolaLSQ(inlierPts) : best.fit;
  const finalInliers = points.map((pt) => Math.abs(evalFit(fit, pt.x, pt.y)) <= inlierTol);
  return { fit, inliers: finalInliers };
}

export interface LaunchSolution {
  /** 反推出射速度（米/秒，分析平面内） */
  v0: Vec2;
  /** 出射速率（米/秒） */
  speed: number;
  /** 出射角：相对水平面（度，90 为竖直向上） */
  angleFromHorizontal: number;
  /** 相对竖直方向的张角（度，0 为正向上），带左右符号，右正左负 */
  tiltFromVertical: number;
  /** 理论最高点（米） */
  apex: number;
}

/**
 * 由拟合抛物线 + 击打点反推出射速度。
 * 推导（分析平面米制，y 向上，重力 g，击打点在原点附近）：
 *   y = a x² + b x + c:
 *     a = -g/(2 vx²)          → vx = sqrt(-g/(2a))
 *     击打点斜率 b0 = 2a xs + b = vy/vx
 *   x = p y² + q y + r:
 *     p = vx·g/vy³,  q = vx/vy → vy = sqrt(g·q/p),  vx = q·vy
 * 近竖直（xfy）时 q≈0，上式病态，改走 backProjectRobust 的弦长参数化。
 */
export function backProjectLaunch(fit: ParabolaFit, strike: Vec2, g = GRAVITY): LaunchSolution {
  let vx: number;
  let vy: number;
  if (fit.kind === 'yfx') {
    const a = fit.a as number;
    if (a >= 0) throw new Error('抛物线开口方向错误（重力应使 a<0）');
    const slope0 = 2 * a * strike.x + (fit.b as number);
    vx = Math.sqrt(-g / (2 * a));
    vy = slope0 * vx;
  } else {
    const p = fit.p as number;
    const q0 = 2 * p * strike.y + (fit.q as number);
    if (Math.abs(p) < 1e-12 || Math.abs(q0) < 1e-9) throw new Error('近竖直拟合曲率不足');
    vy = Math.sqrt(Math.abs((g * q0) / p));
    vx = q0 * vy;
  }
  return finalize({ x: vx, y: vy }, strike, g);
}

/**
 * 稳健反推：直接对平面轨迹点做“时间参数化”二次拟合。
 * 抛物线运动满足 x = vx·t + x0，y = vy·t - ½g·t² + y0。
 * 用归一化弦长 s∈[0,1] 作伪时间，先拟合几何，再由竖直二次项解出时间尺度，
 * 对近竖直轨迹不依赖 q≈0 的除法，数值稳定。
 *
 * @param planePoints 分析平面米制轨迹点（任意顺序，内部按距击打点排序）
 */
export function backProjectRobust(
  planePoints: Vec2[],
  strike: Vec2,
  g = GRAVITY,
  initialVy?: number,
): LaunchSolution {
  if (planePoints.length < 6) throw new Error('稳健反推至少需要 6 个点');
  // 按距击打点距离排序（光轨从击打端向外）
  const pts = [...planePoints].sort(
    (a, b) => (a.x - strike.x) ** 2 + (a.y - strike.y) ** 2
      - ((b.x - strike.x) ** 2 + (b.y - strike.y) ** 2),
  );
  // 初始 vy：优先用拟合抛物线外推弧顶（碎片常不含弧顶，实测 yMax 会低估）。
  const yMax = Math.max(...pts.map((p) => p.y - strike.y));
  let vy = initialVy && initialVy > 1
    ? initialVy
    : Math.sqrt(Math.max(1, 2 * g * Math.max(0.1, yMax)));
  let vx = 0;
  let prevVy = vy;
  for (let iter = 0; iter < 6; iter++) {
    // 由每个点的 y（相对击打高度）反解物理时间，取上升支小根
    const times: number[] = [];
    for (const p of pts) {
      const relY = p.y - strike.y;
      const disc = Math.max(0, vy * vy - 2 * g * relY);
      const t = (vy - Math.sqrt(disc)) / g;
      times.push(t);
    }
    const valid = times.map((t, i) => ({ t, p: pts[i] })).filter((o) => Number.isFinite(o.t) && o.t >= -0.05);
    if (valid.length < 4) throw new Error('物理时间重参数化有效点不足');
    try {
      // x(t) = x0 + vx·t 线性拟合
      const [vxFit] = lstsqSafe(valid.map((o) => [o.t, 1]), valid.map((o) => o.p.x));
      // y(t) = y0 + vy·t - ½g·t²，对 vy 做线性最小二乘
      const A = valid.map((o) => [o.t, 1]);
      const rhs = valid.map((o) => o.p.y - strike.y + 0.5 * g * o.t * o.t);
      const [vyFit] = lstsqSafe(A, rhs);
      vx = vxFit;
      vy = Math.max(1, vyFit);
      // 收敛即停
      if (Math.abs(vy - prevVy) < 0.02) break;
      prevVy = vy;
    } catch {
      // 某次迭代拟合奇异：保留当前估计并停止迭代
      break;
    }
  }
  if (!(vy > 0)) throw new Error('稳健反推竖直速度非正');
  return finalize({ x: vx, y: vy }, strike, g);
}

/** 根据轨迹末端相对击打点的方向校正水平速度符号 */
export function correctLaunchSign(sol: LaunchSolution, farPoint: Vec2, strike: Vec2): LaunchSolution {
  const v = { ...sol.v0 };
  if (Math.sign(farPoint.x - strike.x) !== 0 && Math.sign(v.x) !== Math.sign(farPoint.x - strike.x)) {
    v.x = -v.x;
  }
  // vy 必须向上（击打瞬间）
  if (v.y < 0) v.y = -v.y;
  return finalize(v, strike);
}

function finalize(v: Vec2, _strike: Vec2, g = GRAVITY): LaunchSolution {
  const speed = Math.hypot(v.x, v.y);
  const angleFromHorizontal = (Math.atan2(v.y, Math.abs(v.x)) * 180) / Math.PI;
  const tiltFromVertical = (Math.atan2(v.x, v.y) * 180) / Math.PI;
  return {
    v0: v,
    speed,
    angleFromHorizontal: clamp(angleFromHorizontal, 0, 90),
    tiltFromVertical,
    apex: apexHeight(v, g),
  };
}

/** 求拟合曲线上离 p 最近的点（沿参数 u 网格搜索 + 二次细化） */
export function nearestOnFit(fit: ParabolaFit, p: Vec2, range: [number, number]): Vec2 {
  const steps = 48;
  let bestU = range[0];
  let bestD = Infinity;
  for (let i = 0; i <= steps; i++) {
    const u = range[0] + ((range[1] - range[0]) * i) / steps;
    const q = pointOnFit(fit, u);
    const d = (q.x - p.x) ** 2 + (q.y - p.y) ** 2;
    if (d < bestD) { bestD = d; bestU = u; }
  }
  const du = (range[1] - range[0]) / steps;
  for (let refine = 0; refine < 4; refine++) {
    const lo = bestU - du;
    const hi = bestU + du;
    for (let i = 0; i <= 8; i++) {
      const u = lo + ((hi - lo) * i) / 8;
      const q = pointOnFit(fit, u);
      const d = (q.x - p.x) ** 2 + (q.y - p.y) ** 2;
      if (d < bestD) { bestD = d; bestU = u; }
    }
  }
  return pointOnFit(fit, bestU);
}
