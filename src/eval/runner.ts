/**
 * 对全部合成场景跑完整管线并输出验收报告。
 * 浏览器与 Node 共用同一套纯 TS 分析内核。
 */
import { scenePresets, SceneConfig } from '../synth/scene';
import { generateScene } from '../synth/generator';
import { binarize, zhangSuen } from '../extraction/imageProc';
import { runPipeline } from '../core/analyzer';
import { buildCamera, gravityUpVector } from '../core/camera';
import { AnalysisResult, SyntheticGroundTruth } from '../core/types';
import { buildReport, evaluateScene, SceneMetrics, DatasetReport } from '../eval/metrics';

export function runAnalysisOnSynthetic(gt: SyntheticGroundTruth, cfg: SceneConfig): AnalysisResult {
  const mask = binarize(gt.image);
  const skel = zhangSuen(mask);
  const cam = buildCamera(cfg.camera);
  return runPipeline({
    width: cfg.width,
    height: cfg.height,
    calibration: gt.calibration,
    skeleton: skel,
    gravityUp: gravityUpVector(cam),
    rngSeed: cfg.seed,
  });
}

export interface RunOptions {
  /** 只跑名称包含该串的场景 */
  nameFilter?: string;
  onScene?: (name: string, index: number, total: number) => void;
}

export function runDataset(opts: RunOptions = {}): { metrics: SceneMetrics[]; report: DatasetReport } {
  const configs = scenePresets().filter((c) => !opts.nameFilter || c.name.includes(opts.nameFilter));
  const metrics: SceneMetrics[] = [];
  configs.forEach((cfg, i) => {
    opts.onScene?.(cfg.name, i, configs.length);
    const gt = generateScene(cfg);
    const result = runAnalysisOnSynthetic(gt, cfg);
    metrics.push(evaluateScene(gt, result));
  });
  return { metrics, report: buildReport(metrics) };
}
