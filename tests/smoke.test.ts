import { describe, it, expect } from 'vitest';
import { generateScene } from '../src/synth/generator';
import { scenePresets } from '../src/synth/scene';
import { binarize, zhangSuen } from '../src/extraction/imageProc';
import { runPipeline } from '../src/core/analyzer';
import { buildCamera, gravityUpVector } from '../src/core/camera';

function runOne(name: string) {
  const cfg = scenePresets().find((c) => c.name === name)!;
  const gt = generateScene(cfg);
  const mask = binarize(gt.image);
  const skel = zhangSuen(mask);
  const cam = buildCamera(cfg.camera);
  const result = runPipeline({
    width: cfg.width,
    height: cfg.height,
    calibration: gt.calibration,
    skeleton: skel,
    gravityUp: gravityUpVector(cam),
    rngSeed: cfg.seed,
  });
  return { cfg, gt, result };
}

describe('端到端冒烟测试', () => {
  it('平面圆正花伞 2s 场景可完整跑通', () => {
    const { gt, result } = runOne('planar_round_2s');
    expect(gt.sparks.length).toBeGreaterThan(80);
    expect(result.tracks.length).toBeGreaterThan(60);
    expect(result.strike.support).toBeGreaterThanOrEqual(3);
    expect(Number.isFinite(result.umbrella.meanTiltDeg)).toBe(true);
    expect(result.umbrella.sampleCount).toBeGreaterThan(30);
  });

  it('打歪场景输出非零倾斜方向', () => {
    const { result } = runOne('planar_tiltRight_2s');
    expect(result.umbrella.tiltDirection).toContain('右');
  });

  it('滚转机位仍可完成分析', () => {
    const { result } = runOne('view_roll12_2s');
    expect(result.tracks.length).toBeGreaterThan(50);
    expect(Math.abs((result.gravityAngleRad * 180) / Math.PI)).toBeGreaterThan(8);
  });
});
