/**
 * 合成打铁花长曝光照片生成器。
 * 每个场景输出：可直接送入分析管线的 8 位 RGBA 图、逐像素真值标签、
 * 每颗铁花的物理真值、花棚标定点与花伞整体真值。
 */
import { Vec2, Rng, clamp, quantile, deg2rad, rad2deg } from '../core/math2d';
import { buildCamera, projectWorld, CameraRuntime, Vec3 } from '../core/camera';
import { GRAVITY } from '../core/physics';
import {
  CalibrationPoint,
  RawImage,
  SparkGroundTruth,
  SyntheticGroundTruth,
  UmbrellaGroundTruth,
} from '../core/types';
import { SceneConfig } from './scene';
import { FloatFramebuffer } from './rasterizer';

const DT = 0.006; // 物理采样步长（秒），投影后相邻像素间距约 2-3px

interface SparkSpec {
  id: number;
  v0World: Vec3;
  v0Frontal: Vec2;
  tiltDeg: number;
  birth: number;
  death: number;
  naturalLanding: number;
  incomplete: boolean;
  color: [number, number, number];
  baseIntensity: number;
  gap: [number, number] | null;
}

export function generateScene(cfg: SceneConfig): SyntheticGroundTruth {
  const rng = new Rng(cfg.seed);
  const cam = buildCamera(cfg.camera);
  const strikeWorld: Vec3 = { ...cfg.strike };
  const fb = new FloatFramebuffer(cfg.width, cfg.height);
  fb.paintBackground(rng, cfg.noiseLevel);

  const specs = sampleSparks(cfg, rng);
  const sparks: SparkGroundTruth[] = [];

  for (const spec of specs) {
    const { pixelPath, visibleDuration, t1 } = renderSpark(cfg, cam, spec, fb, rng);
    if (pixelPath.length < 4) continue;
    const clippedByShutter = t1 < spec.death - 0.02;
    const incomplete = spec.incomplete || clippedByShutter || visibleDuration < 0.25;
    const speed = Math.hypot(spec.v0Frontal.x, spec.v0Frontal.y);
    sparks.push({
      id: spec.id,
      v0World: spec.v0World,
      v0Frontal: spec.v0Frontal,
      angleDeg: rad2deg(Math.atan2(spec.v0Frontal.y, Math.abs(spec.v0Frontal.x))),
      tiltFromVerticalDeg: spec.tiltDeg,
      birthTime: spec.birth,
      deathTime: spec.death,
      incomplete,
      pixelPath,
      visibleDuration,
    });
    void speed;
  }

  const image: RawImage = fb.toImage(1.15 * cfg.brightness);
  const strikePx = projectWorld(cam, strikeWorld);
  if (!strikePx) throw new Error('击打点投影失败');

  const calibration = buildCalibration(cam, strikeWorld);
  const umbrella = summarizeUmbrella(sparks);

  return {
    image,
    sparks,
    strikeWorld,
    strikePx,
    calibration,
    umbrella,
    cameraRollDeg: cfg.camera.roll,
    shutterSec: cfg.shutterSec,
    sceneName: cfg.name,
  };
}

function sampleSparks(cfg: SceneConfig, rng: Rng): SparkSpec[] {
  const specs: SparkSpec[] = [];
  for (let id = 0; id < cfg.sparkCount; id++) {
    // 带符号张角：均值 + 高斯散布，裁剪到 ±tiltSpread
    const tiltDeg = clamp(
      cfg.meanTiltDeg + rng.gaussian(0, cfg.tiltSpreadDeg / 1.8),
      cfg.meanTiltDeg - cfg.tiltSpreadDeg,
      cfg.meanTiltDeg + cfg.tiltSpreadDeg,
    );
    const depthDeg = cfg.depthSpreadDeg === 0 ? 0 : rng.gaussian(0, cfg.depthSpreadDeg / 1.8);
    const speed = rng.uniform(cfg.speedRange[0], cfg.speedRange[1]);
    const tilt = deg2rad(tiltDeg);
    const depth = deg2rad(depthDeg);
    // 方向：竖直为轴，先在正面内偏 tilt，再向深度方向偏 depth
    const dir: Vec3 = {
      x: Math.sin(tilt) * Math.cos(depth),
      y: Math.cos(tilt) * Math.cos(depth),
      z: Math.sin(depth),
    };
    const v0World: Vec3 = { x: speed * dir.x, y: speed * dir.y, z: speed * dir.z };
    const v0Frontal: Vec2 = { x: speed * Math.sin(tilt), y: speed * Math.cos(tilt) };

    const birth = Math.max(0, rng.gaussian(cfg.birthSpreadSec * 0.4, cfg.birthSpreadSec * 0.5));
    const naturalLanding = (2 * v0World.y) / GRAVITY;
    const diesEarly = rng.next() < cfg.incompleteFraction;
    const death = diesEarly
      ? birth + rng.uniform(0.3, 0.85) * Math.max(0.1, naturalLanding - birth)
      : naturalLanding;

    const hasGap = !diesEarly && rng.next() < 0.08;
    const gapStart = hasGap ? rng.uniform(0.2, 0.7) * naturalLanding : 0;
    const gap: [number, number] | null = hasGap
      ? [gapStart, gapStart + rng.uniform(0.02, 0.045)]
      : null;

    const warm = rng.uniform(-0.06, 0.06);
    specs.push({
      id,
      v0World,
      v0Frontal,
      tiltDeg,
      birth,
      death,
      naturalLanding,
      incomplete: diesEarly,
      color: [1.0, clamp(0.72 + warm, 0.6, 0.82), clamp(0.34 + warm * 0.5, 0.25, 0.45)],
      baseIntensity: rng.uniform(0.85, 1.5) * cfg.brightness,
      gap,
    });
  }
  return specs;
}

function renderSpark(
  cfg: SceneConfig,
  cam: CameraRuntime,
  spec: SparkSpec,
  fb: FloatFramebuffer,
  rng: Rng,
): { pixelPath: Vec2[]; visibleDuration: number; t0: number; t1: number } {
  const t0 = Math.max(0, spec.birth);
  const t1 = Math.min(spec.death, cfg.shutterSec);
  const pixelPath: Vec2[] = [];
  let prev: Vec2 | null = null;
  let flicker = 1;

  for (let t = t0; t <= t1 + 1e-9; t += DT) {
    const inGap = spec.gap !== null && t >= spec.gap[0] && t <= spec.gap[1];
    const x = spec.v0World.x * t;
    const y = spec.v0World.y * t - 0.5 * GRAVITY * t * t;
    const z = spec.v0World.z * t;
    const world: Vec3 = {
      x: cfg.strike.x + x,
      y: cfg.strike.y + y,
      z: cfg.strike.z + z,
    };
    const px = projectWorld(cam, world);
    if (px && px.x >= -4 && px.x <= cfg.width + 4 && px.y >= -4 && px.y <= cfg.height + 4) {
      pixelPath.push(px);
      if (!inGap && prev) {
        if (rng.next() < 0.08) flicker = rng.uniform(0.55, 1.15);
        fb.splatLine(prev, px, spec.id, spec.color, spec.baseIntensity * flicker, 1.25);
      }
      prev = px;
    } else {
      prev = null;
    }
  }
  return { pixelPath, visibleDuration: Math.max(0, t1 - t0), t0, t1 };
}

/** 花棚标定点：立柱间距 8m、高 5m，位于过击打点的正面平面内 */
function buildCalibration(cam: CameraRuntime, strike: Vec3): CalibrationPoint[] {
  const s = strike;
  const worldPts: Vec2[] = [
    { x: -4, y: -1.6 }, // 左柱脚（相对击打面 y=0）
    { x: 4, y: -1.6 },  // 右柱脚
    { x: -4, y: 0.9 },  // 左柱顶
    { x: 4, y: 0.9 },   // 右柱顶
    { x: -4, y: -0.35 },// 左柱中点
    { x: 4, y: -0.35 }, // 右柱中点
    { x: 0, y: 0.9 },   // 横梁中点
    { x: 0, y: -1.6 },  // 地面中点
  ];
  const out: CalibrationPoint[] = [];
  for (const w of worldPts) {
    const px = projectWorld(cam, { x: s.x + w.x, y: s.y + w.y, z: s.z });
    if (px) out.push({ px, world: w });
  }
  return out;
}

function summarizeUmbrella(sparks: SparkGroundTruth[]): UmbrellaGroundTruth {
  const usable = sparks.filter((s) => s.visibleDuration >= 0.2);
  const tilts = usable.map((s) => s.tiltFromVerticalDeg);
  const apexes = usable.map((s) => s.v0Frontal.y ** 2 / (2 * GRAVITY));
  const speeds = usable.map((s) => Math.hypot(s.v0Frontal.x, s.v0Frontal.y));
  const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);
  return {
    meanTiltDeg: mean(tilts),
    openingDeg: quantile(tilts, 0.95) - quantile(tilts, 0.05),
    meanApex: mean(apexes),
    meanSpeed: mean(speeds),
    leftCount: tilts.filter((t) => t < 0).length,
    rightCount: tilts.filter((t) => t >= 0).length,
  };
}
