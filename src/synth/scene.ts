/**
 * 合成打铁花长曝光照片的场景配置与预设。
 * 预设覆盖：不同快门时间、花伞形状（圆正/打歪/低矮/不对称）、机位（方位/俯仰/距离/滚转）。
 */
import { Rng } from '../core/math2d';
import { CameraParams } from '../core/camera';

export interface SceneConfig {
  name: string;
  seed: number;
  width: number;
  height: number;
  /** 曝光时长（秒） */
  shutterSec: number;
  /** 铁花数量 */
  sparkCount: number;
  /** 击打点世界坐标（米，y 为离地高度） */
  strike: { x: number; y: number; z: number };
  /** 出射速率区间（米/秒） */
  speedRange: [number, number];
  /** 花伞平均张角（度，相对竖直方向，带符号：正=偏右） */
  meanTiltDeg: number;
  /** 张角散布（度，单侧） */
  tiltSpreadDeg: number;
  /** 深度方向角散布（度，0 表示严格共面的平面花伞） */
  depthSpreadDeg: number;
  /** 半路熄灭（半截光轨）比例 */
  incompleteFraction: number;
  /** 铁花产生的时间散布（秒） */
  birthSpreadSec: number;
  camera: CameraParams;
  /** 亮度整体增益 */
  brightness: number;
  /** 背景噪声强度 */
  noiseLevel: number;
}

export const IMG_W = 800;
export const IMG_H = 600;

function baseCamera(overrides: Partial<CameraParams> = {}): CameraParams {
  return {
    eye: { x: 0, y: 3.2, z: -26 },
    target: { x: 0, y: 4.2, z: 0 },
    fx: 760,
    fy: 760,
    cx: IMG_W / 2,
    cy: IMG_H / 2,
    roll: 0,
    width: IMG_W,
    height: IMG_H,
    ...overrides,
  };
}

/**
 * 数据集矩阵：快门 {1s,2s,3s} × 花伞形状 × 机位。
 * planar 系列深度散布为 0，用于严格的物理量精度验收；
 * cone 系列带深度分量，用于检验透视下的鲁棒性。
 */
export function scenePresets(): SceneConfig[] {
  const scenes: SceneConfig[] = [];
  const shutters = [1, 2, 3];

  // —— 平面花伞（严格共面，主验收集）——
  const planarShapes: Array<{ label: string } & Pick<SceneConfig, 'meanTiltDeg' | 'tiltSpreadDeg' | 'speedRange' | 'incompleteFraction'>> = [
    { label: 'round', meanTiltDeg: 0, tiltSpreadDeg: 38, speedRange: [13, 17], incompleteFraction: 0.28 },
    { label: 'tiltRight', meanTiltDeg: 18, tiltSpreadDeg: 26, speedRange: [13, 17], incompleteFraction: 0.28 },
    { label: 'tiltLeft', meanTiltDeg: -18, tiltSpreadDeg: 26, speedRange: [13, 17], incompleteFraction: 0.28 },
    { label: 'low', meanTiltDeg: 0, tiltSpreadDeg: 42, speedRange: [9.5, 12.5], incompleteFraction: 0.3 },
    { label: 'asym', meanTiltDeg: 8, tiltSpreadDeg: 34, speedRange: [11, 18], incompleteFraction: 0.25 },
  ];

  let seed = 1000;
  for (const shape of planarShapes) {
    for (const shutter of shutters) {
      scenes.push({
        name: `planar_${shape.label}_${shutter}s`,
        seed: seed++,
        width: IMG_W,
        height: IMG_H,
        shutterSec: shutter,
        sparkCount: 120,
        strike: { x: 0, y: 1.6, z: 0 },
        depthSpreadDeg: 0,
        birthSpreadSec: 0.12,
        brightness: 1.0,
        noiseLevel: 3.0,
        camera: baseCamera(),
        ...shape,
      });
    }
  }

  // —— 机位变化（2s 快门，圆正花伞）——
  const viewpoints: Array<{ name: string; cam: Partial<CameraParams> }> = [
    { name: 'azimuthLeft', cam: { eye: { x: -7, y: 3.2, z: -26 } } },
    { name: 'azimuthRight', cam: { eye: { x: 7, y: 3.2, z: -26 } } },
    { name: 'high', cam: { eye: { x: 0, y: 8.5, z: -26 }, target: { x: 0, y: 3.5, z: 0 } } },
    { name: 'near', cam: { eye: { x: 0, y: 3.2, z: -18 } } },
    { name: 'roll12', cam: { roll: 12 } },
    { name: 'rollNeg8', cam: { roll: -8 } },
  ];
  for (const vp of viewpoints) {
      scenes.push({
      name: `view_${vp.name}_2s`,
      seed: seed++,
      width: IMG_W,
      height: IMG_H,
      shutterSec: 2,
      sparkCount: 120,
      strike: { x: 0, y: 1.6, z: 0 },
      depthSpreadDeg: 0,
      birthSpreadSec: 0.12,
      brightness: 1.0,
      noiseLevel: 3.0,
      speedRange: [13, 17],
      meanTiltDeg: 0,
      tiltSpreadDeg: 38,
      incompleteFraction: 0.28,
      camera: baseCamera(vp.cam),
    });
  }

  // —— 三维锥状花伞（带深度，透视鲁棒性集）——
  const coneShapes = [
    { label: 'round', meanTiltDeg: 0, tiltSpreadDeg: 36 },
    { label: 'tiltRight', meanTiltDeg: 16, tiltSpreadDeg: 26 },
  ];
  for (const shape of coneShapes) {
    for (const shutter of [2, 3]) {
      scenes.push({
        name: `cone_${shape.label}_${shutter}s`,
        seed: seed++,
        width: IMG_W,
        height: IMG_H,
        shutterSec: shutter,
        sparkCount: 140,
        strike: { x: 0, y: 1.6, z: 0 },
        speedRange: [13, 17],
        depthSpreadDeg: 10,
        birthSpreadSec: 0.12,
        brightness: 1.0,
        noiseLevel: 3.0,
        incompleteFraction: 0.3,
        camera: baseCamera(),
        ...shape,
      });
    }
  }

  return scenes;
}

export function makeRng(seed: number): Rng {
  return new Rng(seed);
}
