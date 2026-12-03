/**
 * 分析 Web Worker：在后台线程执行 骨架提取→链接→抛物线拟合→物理反推→花伞分析。
 * 主线程仅负责图像解码、标定交互与渲染。
 */
import { binarize, zhangSuen } from '../extraction/imageProc';
import type { BinaryMask } from '../extraction/imageProc';
import { runPipeline } from '../core/analyzer';
import type { CalibrationPoint, RawImage, AnalysisResult } from '../core/types';

export interface AnalyzeRequest {
  image: RawImage;
  calibration: CalibrationPoint[];
  gravityUp: { x: number; y: number };
  useOpenCV?: boolean;
}

export interface AnalyzeResponse {
  ok: boolean;
  result?: AnalysisResult;
  error?: string;
  stage?: string;
}

self.onmessage = (ev: MessageEvent<AnalyzeRequest>): void => {
  const { image, calibration, gravityUp, useOpenCV } = ev.data;
  const post = (msg: AnalyzeResponse): void => (self as unknown as Worker).postMessage(msg);
  try {
    let skel: BinaryMask;
    if (useOpenCV) {
      // 动态加载仅在浏览器存在的 OpenCV 后端，避免 Node/测试环境打包失败
      import('../extraction/opencvBackend')
        .then(async (m) => {
          skel = await m.extractSkeletonCV(image);
          runAndReply();
        })
        .catch(() => {
          skel = zhangSuen(binarize(image));
          runAndReply();
        });
      return;
    }
    skel = zhangSuen(binarize(image));
    runAndReply();

    function runAndReply(): void {
      const result = runPipeline({
        width: image.width,
        height: image.height,
        calibration,
        skeleton: skel,
        gravityUp,
      });
      post({ ok: true, result, stage: 'done' });
    }
  } catch (e) {
    post({ ok: false, error: (e as Error).message });
  }
};
