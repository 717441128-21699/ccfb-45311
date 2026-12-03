/**
 * 纯 TS 光栅化器：浮点帧缓冲累积长曝光光强，再做色调映射输出 8 位 RGBA。
 * 同时维护逐像素真值标签 labelMap，供链接正确率评估。
 */
import { Vec2, Rng, clamp } from '../core/math2d';
import { RawImage } from '../core/types';

export class FloatFramebuffer {
  readonly width: number;
  readonly height: number;
  /** RGB 光强（线性空间，未钳制） */
  readonly rgb: Float32Array;
  /** 逐像素真值标签（-1 = 背景） */
  readonly labels: Int32Array;
  /** 每个标签在各像素上的累计光强，用于交叉处标签裁决 */
  private readonly labelWeight: Float32Array;

  constructor(width: number, height: number) {
    this.width = width;
    this.height = height;
    this.rgb = new Float32Array(width * height * 3);
    this.labels = new Int32Array(width * height).fill(-1);
    this.labelWeight = new Float32Array(width * height);
  }

  /**
   * 以高斯光核绘制一条线段。
   * @param color [r,g,b] 光色
   * @param intensity 峰值光强
   * @param radius 光晕半径（像素）
   */
  splatLine(a: Vec2, b: Vec2, label: number, color: [number, number, number], intensity: number, radius: number): void {
    const minX = Math.max(0, Math.floor(Math.min(a.x, b.x) - radius - 1));
    const maxX = Math.min(this.width - 1, Math.ceil(Math.max(a.x, b.x) + radius + 1));
    const minY = Math.max(0, Math.floor(Math.min(a.y, b.y) - radius - 1));
    const maxY = Math.min(this.height - 1, Math.ceil(Math.max(a.y, b.y) + radius + 1));
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const segLen2 = dx * dx + dy * dy || 1e-9;
    const sigma2 = (radius * 0.62) ** 2;
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        const t = clamp(((x - a.x) * dx + (y - a.y) * dy) / segLen2, 0, 1);
        const px = a.x + t * dx;
        const py = a.y + t * dy;
        const d2 = (x - px) ** 2 + (y - py) ** 2;
        const w = intensity * Math.exp(-d2 / (2 * sigma2));
        if (w < 0.002) continue;
        const idx = y * this.width + x;
        this.rgb[idx * 3] += color[0] * w;
        this.rgb[idx * 3 + 1] += color[1] * w;
        this.rgb[idx * 3 + 2] += color[2] * w;
        // 交叉处标签归当前更强贡献者
        if (w > this.labelWeight[idx]) {
          this.labelWeight[idx] = w;
          this.labels[idx] = label;
        }
      }
    }
  }

  /** 暗背景：近黑蓝渐变 + 读数噪声 + 少量暗角（光强尺度远低于铁花 splat） */
  paintBackground(rng: Rng, noiseLevel: number): void {
    for (let y = 0; y < this.height; y++) {
      for (let x = 0; x < this.width; x++) {
        const idx = y * this.width + x;
        const grad = 0.025 + 0.02 * (1 - y / this.height);
        const n = rng.gaussian(0, noiseLevel * 0.004);
        const vignette = 1 - 0.25 * ((x / this.width - 0.5) ** 2 + (y / this.height - 0.5) ** 2);
        this.rgb[idx * 3] = Math.max(0, (grad + n) * vignette);
        this.rgb[idx * 3 + 1] = Math.max(0, (grad + n) * vignette);
        this.rgb[idx * 3 + 2] = Math.max(0, (grad * 1.6 + n) * vignette);
      }
    }
  }

  /** 软色调映射（Reinhard）输出 8 位图 */
  toImage(exposure: number): RawImage {
    const data = new Uint8ClampedArray(this.width * this.height * 4);
    for (let i = 0; i < this.width * this.height; i++) {
      for (let c = 0; c < 3; c++) {
        const lin = this.rgb[i * 3 + c] * exposure;
        const mapped = lin / (1 + lin);
        data[i * 4 + c] = Math.round(255 * Math.pow(mapped, 0.9));
      }
      data[i * 4 + 3] = 255;
    }
    return { width: this.width, height: this.height, data, labelMap: this.labels.slice() };
  }
}
