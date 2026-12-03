/**
 * 纯 TS 图像处理：灰度化、Otsu 阈值、Zhang-Suen 细化。
 * 与浏览器端 OpenCV.js 后端产出同构的二值/骨架掩码，便于无浏览器自动化测试。
 */
import { Vec2 } from '../core/math2d';
import { RawImage } from '../core/types';

export function toGrayscale(img: RawImage): Float32Array {
  const { width: w, height: h, data } = img;
  const gray = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    // Rec.601 亮度
    gray[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
  }
  return gray;
}

/** Otsu 自动阈值（返回 0..255） */
export function otsuThreshold(gray: Float32Array): number {
  const hist = new Array<number>(256).fill(0);
  for (let i = 0; i < gray.length; i++) hist[clamp255(gray[i])]++;
  const total = gray.length;
  let sum = 0;
  for (let t = 0; t < 256; t++) sum += t * hist[t];
  let sumB = 0;
  let wB = 0;
  let maxVar = -1;
  let threshold = 128;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sum - sumB) / wF;
    const between = wB * wF * (mB - mF) * (mB - mF);
    if (between > maxVar) {
      maxVar = between;
      threshold = t;
    }
  }
  return threshold;
}

function clamp255(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : v | 0;
}

export interface BinaryMask {
  width: number;
  height: number;
  /** 1 = 前景（亮光轨） */
  data: Uint8Array;
  threshold: number;
}

/** 双阈值：高阈值定核心，低阈值吸收较暗的光轨尾段；返回形态学干净的二值掩码 */
export function binarize(img: RawImage): BinaryMask {
  const gray = toGrayscale(img);
  const t = otsuThreshold(gray);
  const hi = Math.max(20, t);
  const lo = Math.max(12, t * 0.62);
  const { width: w, height: h } = img;
  const strong = new Uint8Array(w * h);
  const weak = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    if (gray[i] >= hi) strong[i] = 1;
    else if (gray[i] >= lo) weak[i] = 1;
  }
  // 弱像素仅当与强像素连通时保留（BFS 洪水）
  const mask = new Uint8Array(w * h);
  const queue: number[] = [];
  for (let i = 0; i < w * h; i++) {
    if (strong[i]) {
      mask[i] = 1;
      queue.push(i);
    }
  }
  while (queue.length) {
    const idx = queue.pop() as number;
    const x = idx % w;
    const y = (idx / w) | 0;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        const nx = x + dx;
        const ny = y + dy;
        if (nx < 0 || ny >= w || ny < 0 || ny >= h) continue;
        const ni = ny * w + nx;
        if (weak[ni] && !mask[ni]) {
          mask[ni] = 1;
          queue.push(ni);
        }
      }
    }
  }
  // 去除面积过小的噪点块（< 12 px）
  removeSmallComponents(mask, w, h, 12);
  return { width: w, height: h, data: mask, threshold: hi };
}

function removeSmallComponents(mask: Uint8Array, w: number, h: number, minSize: number): void {
  const seen = new Uint8Array(w * h);
  for (let start = 0; start < w * h; start++) {
    if (!mask[start] || seen[start]) continue;
    const comp: number[] = [start];
    seen[start] = 1;
    const q = [start];
    while (q.length) {
      const idx = q.pop() as number;
      const x = idx % w;
      const y = (idx / w) | 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = x + dx;
          const ny = y + dy;
          if (nx < 0 || ny >= w || ny < 0 || ny >= h) continue;
          const ni = ny * w + nx;
          if (mask[ni] && !seen[ni]) {
            seen[ni] = 1;
            q.push(ni);
            comp.push(ni);
          }
        }
      }
    }
    if (comp.length < minSize) for (const i of comp) mask[i] = 0;
  }
}

/** Zhang-Suen 细化，返回单像素宽骨架掩码（图外按 0 处理，含边界像素） */
export function zhangSuen(mask: BinaryMask): BinaryMask {
  const { width: w, height: h } = mask;
  const img = mask.data.slice();
  const get = (x: number, y: number): number =>
    x < 0 || y < 0 || x >= w || y >= h ? 0 : img[y * w + x];
  let changed = true;
  while (changed) {
    changed = false;
    for (const step of [0, 1] as const) {
      const remove: number[] = [];
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const p = y * w + x;
          if (!img[p]) continue;
          // P2..P9 顺时针
          const n = [
            get(x, y - 1), get(x + 1, y - 1), get(x + 1, y), get(x + 1, y + 1),
            get(x, y + 1), get(x - 1, y + 1), get(x - 1, y), get(x - 1, y - 1),
          ];
          const B = n.reduce((a, b) => a + b, 0);
          if (B < 2 || B > 6) continue;
          // 0→1 跳变次数 A
          let A = 0;
          for (let k = 0; k < 8; k++) if (n[k] === 0 && n[(k + 1) % 8] === 1) A++;
          if (A !== 1) continue;
          if (step === 0) {
            if (n[0] * n[2] * n[4] !== 0) continue; // P2*P4*P6
            if (n[2] * n[4] * n[6] !== 0) continue; // P4*P6*P8
          } else {
            if (n[0] * n[2] * n[6] !== 0) continue; // P2*P4*P8
            if (n[0] * n[4] * n[6] !== 0) continue; // P2*P6*P8
          }
          remove.push(p);
        }
      }
      if (remove.length) {
        changed = true;
        for (const p of remove) img[p] = 0;
      }
    }
  }
  return { width: w, height: h, data: img, threshold: mask.threshold };
}

/** 骨架像素坐标枚举 */
export function skeletonPixels(skel: BinaryMask): Vec2[] {
  const out: Vec2[] = [];
  const { width: w, data } = skel;
  for (let i = 0; i < data.length; i++) if (data[i]) out.push({ x: i % w, y: (i / w) | 0 });
  return out;
}

/** 8 邻域前景邻居索引 */
export function neighborPoints(idx: number, w: number, h: number, data: Uint8Array): number[] {
  const x = idx % w;
  const y = (idx / w) | 0;
  const out: number[] = [];
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      if (dx === 0 && dy === 0) continue;
      const nx = x + dx;
      const ny = y + dy;
      if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
      const ni = ny * w + nx;
      if (data[ni]) out.push(ni);
    }
  }
  return out;
}
