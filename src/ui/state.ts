/** 应用全局状态：在四个页面间共享图像、标定、骨架与分析结果 */
import type { AnalysisResult, CalibrationPoint, RawImage } from '../core/types';
import type { LinkResult } from '../extraction/linker';
import type { BinaryMask } from '../extraction/imageProc';

export interface AppState {
  rawImage: RawImage | null;
  imageBitmap: ImageBitmap | null;
  calibration: CalibrationPoint[];
  gravityUp: { x: number; y: number };
  skeleton: BinaryMask | null;
  link: LinkResult | null;
  result: AnalysisResult | null;
  /** 多棒稳定性对比：同一打花人的若干次分析 */
  performerResults: AnalysisResult[];
  isSynthetic: boolean;
}

export const state: AppState = {
  rawImage: null,
  imageBitmap: null,
  calibration: [],
  gravityUp: { x: 0, y: -1 },
  skeleton: null,
  link: null,
  result: null,
  performerResults: [],
  isSynthetic: false,
};

export function resetAnalysis(): void {
  state.skeleton = null;
  state.link = null;
  state.result = null;
}
