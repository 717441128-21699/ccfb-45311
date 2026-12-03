/**
 * OpenCV.js 浏览器后端：二值化（Otsu）与形态学处理。
 * 细化（Zhang-Suen）与纯 TS 内核共用同一实现（imageProc.ts），
 * 因为 OpenCV.js 的 thinning 非内置、且 WASM 内联 JS 迭代成本高；
 * 这里用 cv 承担计算密集的阈值/连通域，细化走确定性 TS。
 */
import type { RawImage } from '../core/types';
import type { BinaryMask } from './imageProc';
import { zhangSuen } from './imageProc';

// cv 由 vite-plugin 或静态资源在运行时注入到 window
declare global {
  interface Window {
    cv?: any;
  }
}

let cvReadyPromise: Promise<any> | null = null;

/** 异步加载 OpenCV.js：从 public/opencv.js 动态注入，缺失或超时则拒绝（调用方回退 TS） */
export function loadOpenCV(): Promise<any> {
  if (typeof window === 'undefined') return Promise.reject(new Error('OpenCV.js 仅在浏览器可用'));
  if (window.cv && window.cv.Mat) return Promise.resolve(window.cv);
  if (cvReadyPromise) return cvReadyPromise;
  cvReadyPromise = new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = 'opencv.js';
    script.async = true;
    const timeout = setTimeout(() => reject(new Error('OpenCV.js 不可用，回退纯 TS 后端')), 8000);
    script.onload = (): void => {
      const check = (): void => {
        if (window.cv && window.cv.Mat) {
          clearTimeout(timeout);
          resolve(window.cv);
        } else {
          setTimeout(check, 100);
        }
      };
      check();
    };
    script.onerror = (): void => {
      clearTimeout(timeout);
      reject(new Error('opencv.js 未找到，回退纯 TS 后端'));
    };
    document.head.appendChild(script);
  });
  return cvReadyPromise;
}

/** 用 OpenCV.js 的 Otsu 阈值生成二值掩码，再交给 TS Zhang-Suen 细化 */
export async function extractSkeletonCV(img: RawImage): Promise<BinaryMask> {
  const cv = await loadOpenCV();
  const { width: w, height: h, data } = img;
  const src = cv.matFromArray(h, w, cv.CV_8UC4, Array.from(data));
  const gray = new cv.Mat(h, w, cv.CV_8UC1);
  cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
  // Otsu 自动阈值 + 二值化（亮轨迹=白）
  const binary = new cv.Mat(h, w, cv.CV_8UC1);
  cv.threshold(gray, binary, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
  const maskData = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) maskData[i] = binary.data[i] > 0 ? 1 : 0;
  src.delete(); gray.delete(); binary.delete();
  // 细化与后续图算法走纯 TS 内核（保证浏览器/Node 结果一致）
  return zhangSuen({ width: w, height: h, data: maskData, threshold: 0 });
}
