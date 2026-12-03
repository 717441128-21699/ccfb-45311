/**
 * 2D 向量 / 基础数值工具。所有坐标均为普通 {x, y} 对象。
 */
export interface Vec2 {
  x: number;
  y: number;
}

export const v2 = (x: number, y: number): Vec2 => ({ x, y });
export const add = (a: Vec2, b: Vec2): Vec2 => ({ x: a.x + b.x, y: a.y + b.y });
export const sub = (a: Vec2, b: Vec2): Vec2 => ({ x: a.x - b.x, y: a.y - b.y });
export const scale = (a: Vec2, s: number): Vec2 => ({ x: a.x * s, y: a.y * s });
export const dot = (a: Vec2, b: Vec2): number => a.x * b.x + a.y * b.y;
export const cross2 = (a: Vec2, b: Vec2): number => a.x * b.y - a.y * b.x;
export const len = (a: Vec2): number => Math.hypot(a.x, a.y);
export const dist = (a: Vec2, b: Vec2): number => Math.hypot(a.x - b.x, a.y - b.y);
export const norm = (a: Vec2): Vec2 => {
  const l = Math.hypot(a.x, a.y);
  return l < 1e-12 ? { x: 0, y: 0 } : { x: a.x / l, y: a.y / l };
};
export const angleOf = (a: Vec2): number => Math.atan2(a.y, a.x);
export const fromAngle = (theta: number, r = 1): Vec2 => ({ x: r * Math.cos(theta), y: r * Math.sin(theta) });

/** 两个方向向量夹角（弧度，0..PI），方向向量不要求单位化 */
export function angleBetween(a: Vec2, b: Vec2): number {
  const d = dot(a, b) / ((len(a) * len(b)) || 1e-12);
  return Math.acos(clamp(d, -1, 1));
}

export const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));
export const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;

/** 线性最小二乘：求解使 A x ≈ b 的 x（A 为 m×n 行优先） */
export function lstsq(A: number[][], b: number[]): number[] {
  const m = A.length;
  const n = A[0].length;
  // AtA, Atb
  const AtA: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  const Atb: number[] = new Array<number>(n).fill(0);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      Atb[j] += A[i][j] * b[i];
      for (let k = 0; k < n; k++) AtA[j][k] += A[i][j] * A[i][k];
    }
  }
  return solveLinear(AtA, Atb);
}

/** 高斯消元解 n×n 线性方程组（带部分主元） */
export function solveLinear(M: number[][], rhs: number[]): number[] {
  const n = M.length;
  const A = M.map((row, i) => [...row, rhs[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
    if (Math.abs(A[piv][col]) < 1e-12) throw new Error('奇异矩阵，无法求解');
    [A[col], A[piv]] = [A[piv], A[col]];
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = A[r][col] / A[col][col];
      for (let c = col; c <= n; c++) A[r][c] -= f * A[col][c];
    }
  }
  return A.map((row: number[], i: number) => row[n] / row[i]);
}

/** 中位数 */
export function median(xs: number[]): number {
  if (xs.length === 0) return NaN;
  const s = [...xs].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

export function quantile(xs: number[], q: number): number {
  if (xs.length === 0) return NaN;
  const s = [...xs].sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  return s[base + 1] !== undefined ? s[base] + rest * (s[base + 1] - s[base]) : s[base];
}

/** 可复现的确定性随机数（mulberry32），合成数据不依赖 Math.random */
export class Rng {
  private state: number;
  constructor(seed: number) {
    this.state = seed >>> 0;
  }
  next(): number {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  uniform(lo: number, hi: number): number {
    return lo + this.next() * (hi - lo);
  }
  /** Box-Muller 正态采样 */
  gaussian(mu = 0, sigma = 1): number {
    const u = Math.max(this.next(), 1e-12);
    const v = this.next();
    return mu + sigma * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  int(lo: number, hi: number): number {
    return Math.floor(this.uniform(lo, hi + 1));
  }
  pick<T>(arr: T[]): T {
    return arr[this.int(0, arr.length - 1)];
  }
}

/** 简单 3x3 矩阵（行优先，列向量） */
export type Mat3 = number[]; // 长度 9

export const mat3Identity = (): Mat3 => [1, 0, 0, 0, 1, 0, 0, 0, 1];

export function mat3Mul(a: Mat3, b: Mat3): Mat3 {
  const out = new Array<number>(9).fill(0);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      for (let k = 0; k < 3; k++) out[r * 3 + c] += a[r * 3 + k] * b[k * 3 + c];
    }
  }
  return out;
}

export function mat3Apply(H: Mat3, p: Vec2): Vec2 {
  const w = H[6] * p.x + H[7] * p.y + H[8];
  return {
    x: (H[0] * p.x + H[1] * p.y + H[2]) / w,
    y: (H[3] * p.x + H[4] * p.y + H[5]) / w,
  };
}

/** 求 3x3 逆矩阵（伴随式法） */
export function mat3Inv(m: Mat3): Mat3 {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-15) throw new Error('矩阵不可逆');
  const invDet = 1 / det;
  // 转置伴随
  return [A, D, G, B, E, H, C, F, I].map((v) => v * invDet);
}

/** 由 4 对以上点对应求单应矩阵 H（使 H·src = dst），DLT + 归一化 */
export function findHomography(src: Vec2[], dst: Vec2[]): Mat3 {
  if (src.length !== dst.length || src.length < 4) throw new Error('单应至少需要 4 对点');
  const T1 = normalizeTransform(src);
  const T2 = normalizeTransform(dst);
  const sn = src.map((p) => mat3Apply(T1, p));
  const dn = dst.map((p) => mat3Apply(T2, p));
  const rows: number[][] = [];
  for (let k = 0; k < sn.length; k++) {
    const { x, y } = sn[k];
    const { x: u, y: v } = dn[k];
    rows.push([-x, -y, -1, 0, 0, 0, u * x, u * y, u]);
    rows.push([0, 0, 0, -x, -y, -1, v * x, v * y, v]);
  }
  const h = nullVectorSVD(rows);
  let H: Mat3 = [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], h[8]];
  H = mat3Mul(mat3Inv(T2), mat3Mul(H, T1));
  const s = H[8];
  return H.map((v) => v / s);
}

function normalizeTransform(pts: Vec2[]): Mat3 {
  const cx = pts.reduce((s, p) => s + p.x, 0) / pts.length;
  const cy = pts.reduce((s, p) => s + p.y, 0) / pts.length;
  const meanDist = pts.reduce((s, p) => s + Math.hypot(p.x - cx, p.y - cy), 0) / pts.length;
  const s = meanDist < 1e-12 ? 1 : Math.SQRT2 / meanDist;
  return [s, 0, -s * cx, 0, s, -s * cy, 0, 0, 1];
}

/** 求矩阵的零空间向量（AtA 最小特征值对应的特征向量，Jacobi 迭代） */
function nullVectorSVD(A: number[][]): number[] {
  const n = A[0].length;
  const AtA: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (const row of A) for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) AtA[i][j] += row[i] * row[j];
  // Jacobi 特征分解
  const V = mat3LikeIdentity(n);
  for (let iter = 0; iter < 100; iter++) {
    let off = 0;
    let p = 0;
    let q = 1;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const a = Math.abs(AtA[i][j]);
      if (a > off) { off = a; p = i; q = j; }
    }
    if (off < 1e-14) break;
    const app = AtA[p][p];
    const aqq = AtA[q][q];
    const apq = AtA[p][q];
    const phi = 0.5 * Math.atan2(2 * apq, app - aqq);
    const c = Math.cos(phi);
    const s = Math.sin(phi);
    for (let k = 0; k < n; k++) {
      const akp = AtA[k][p];
      const akq = AtA[k][q];
      AtA[k][p] = c * akp + s * akq;
      AtA[k][q] = -s * akp + c * akq;
    }
    for (let k = 0; k < n; k++) {
      const apk = AtA[p][k];
      const aqk = AtA[q][k];
      AtA[p][k] = c * apk + s * aqk;
      AtA[q][k] = -s * apk + c * aqk;
    }
    for (let k = 0; k < n; k++) {
      const vkp = V[k][p];
      const vkq = V[k][q];
      V[k][p] = c * vkp + s * vkq;
      V[k][q] = -s * vkp + c * vkq;
    }
  }
  let minIdx = 0;
  for (let i = 1; i < n; i++) if (AtA[i][i] < AtA[minIdx][minIdx]) minIdx = i;
  const vec = V.map((row) => row[minIdx]);
  const normV = Math.hypot(...vec) || 1;
  return vec.map((v) => v / normV);
}

function mat3LikeIdentity(n: number): number[][] {
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
}

/** 度/弧度转换 */
export const rad2deg = (r: number): number => (r * 180) / Math.PI;
export const deg2rad = (d: number): number => (d * Math.PI) / 180;

/** 圆整角度差到 [-PI, PI] */
export function wrapAngle(a: number): number {
  while (a > Math.PI) a -= 2 * Math.PI;
  while (a < -Math.PI) a += 2 * Math.PI;
  return a;
}
