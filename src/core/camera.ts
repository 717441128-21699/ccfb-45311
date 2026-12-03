/**
 * 针孔相机模型：世界坐标（米，y 竖直向上）→ 图像像素。
 * 支持机位平移、俯仰/偏航/滚转（滚转同时用于模拟“照片重力方向不与像素轴重合”）。
 */
import { Vec2, Mat3, mat3Mul, mat3Apply, mat3Inv, findHomography } from './math2d';

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface CameraParams {
  /** 相机位置（世界坐标，米） */
  eye: Vec3;
  /** 光轴指向（世界坐标） */
  target: Vec3;
  /** 焦距（像素） */
  fx: number;
  fy: number;
  /** 主点（像素） */
  cx: number;
  cy: number;
  /** 传感器滚转角（度，绕光轴），0 表示世界竖直方向投影后与像素 y 轴平行 */
  roll: number;
  width: number;
  height: number;
}

export interface CameraRuntime {
  params: CameraParams;
  /** 世界→相机旋转矩阵（行优先 3x3）；相机坐标 x 右、y 下、z 前 */
  R: Mat3;
  /** 相机坐标下的“竖直向上”向量 */
  upInCamera: Vec3;
}

const v3 = (x: number, y: number, z: number): Vec3 => ({ x, y, z });
const sub3 = (a: Vec3, b: Vec3): Vec3 => v3(a.x - b.x, a.y - b.y, a.z - b.z);
const cross3 = (a: Vec3, b: Vec3): Vec3 =>
  v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
const dot3 = (a: Vec3, b: Vec3): number => a.x * b.x + a.y * b.y + a.z * b.z;
const norm3 = (a: Vec3): Vec3 => {
  const l = Math.hypot(a.x, a.y, a.z) || 1;
  return v3(a.x / l, a.y / l, a.z / l);
};

const WORLD_UP: Vec3 = v3(0, 1, 0);

export function buildCamera(p: CameraParams): CameraRuntime {
  const forward = norm3(sub3(p.target, p.eye));
  let right = norm3(cross3(forward, WORLD_UP));
  let up = cross3(right, forward); // 正交单位向量
  if (p.roll !== 0) {
    const r = (p.roll * Math.PI) / 180;
    const c = Math.cos(r);
    const s = Math.sin(r);
    const newRight = v3(
      c * right.x + s * up.x,
      c * right.y + s * up.y,
      c * right.z + s * up.z,
    );
    const newUp = v3(
      -s * right.x + c * up.x,
      -s * right.y + c * up.y,
      -s * right.z + c * up.z,
    );
    right = newRight;
    up = newUp;
  }
  // 相机坐标：x 右、y 下（像素惯例）、z 前
  const R: Mat3 = [
    right.x, right.y, right.z,
    -up.x, -up.y, -up.z,
    forward.x, forward.y, forward.z,
  ];
  const upInCamera = v3(
    R[0] * WORLD_UP.x + R[1] * WORLD_UP.y + R[2] * WORLD_UP.z,
    R[3] * WORLD_UP.x + R[4] * WORLD_UP.y + R[5] * WORLD_UP.z,
    R[6] * WORLD_UP.x + R[7] * WORLD_UP.y + R[8] * WORLD_UP.z,
  );
  return { params: p, R, upInCamera };
}

/** 世界点 → 像素（相机后方点返回 null） */
export function projectWorld(cam: CameraRuntime, world: Vec3): Vec2 | null {
  const p = sub3(world, cam.params.eye);
  const xc = cam.R[0] * p.x + cam.R[1] * p.y + cam.R[2] * p.z;
  const yc = cam.R[3] * p.x + cam.R[4] * p.y + cam.R[5] * p.z;
  const zc = cam.R[6] * p.x + cam.R[7] * p.y + cam.R[8] * p.z;
  if (zc <= 0.05) return null;
  return {
    x: cam.params.fx * (xc / zc) + cam.params.cx,
    y: cam.params.fy * (yc / zc) + cam.params.cy,
  };
}

/** 照片中的重力方向：像素坐标下“竖直向上”的单位向量 */
export function gravityUpVector(cam: CameraRuntime): Vec2 {
  const u = cam.upInCamera;
  const sx = u.x;
  const sy = -u.y; // 相机 y 向下，取反得到像素系“向上”
  const l = Math.hypot(sx, sy) || 1;
  return { x: sx / l, y: sy / l };
}

/** 世界竖直方向相对像素 -y 轴的偏角（弧度），正值表示重力向上方向偏右 */
export function gravityRollAngle(cam: CameraRuntime): number {
  const g = gravityUpVector(cam);
  return Math.atan2(g.x, -g.y);
}

/**
 * 过击打点、平行于成像面的竖直分析平面（平面内一轴严格沿世界竖直方向）。
 * 返回像素 → 分析平面（米，原点为击打点，y 向上）的单应矩阵。
 */
export function analysisPlaneHomography(cam: CameraRuntime, strikeWorld: Vec3): Mat3 {
  const p = cam.params;
  const forward = v3(cam.R[6], cam.R[7], cam.R[8]);
  const right = v3(cam.R[0], cam.R[1], cam.R[2]);
  const up = v3(-cam.R[3], -cam.R[4], -cam.R[5]);
  const d = dot3(sub3(strikeWorld, p.eye), forward);

  const toPlane = (uv: Vec2): Vec2 => {
    const nx = (uv.x - p.cx) / p.fx;
    const ny = (uv.y - p.cy) / p.fy;
    const ray = norm3(v3(
      nx * right.x - ny * up.x + forward.x,
      nx * right.y - ny * up.y + forward.y,
      nx * right.z - ny * up.z + forward.z,
    ));
    const t = d / dot3(ray, forward);
    const hit = v3(
      p.eye.x + ray.x * t,
      p.eye.y + ray.y * t,
      p.eye.z + ray.z * t,
    );
    const rel = sub3(hit, strikeWorld);
    return { x: dot3(rel, right), y: dot3(rel, up) };
  };
  const cornersPx = [
    { x: 0, y: 0 }, { x: p.width, y: 0 }, { x: p.width, y: p.height }, { x: 0, y: p.height },
  ];
  const cornersPlane = cornersPx.map(toPlane);
  return findHomography(cornersPx, cornersPlane);
}

/** 像素 ↔ 分析平面映射器 */
export class PlaneMapper {
  private H: Mat3;
  private Hinv: Mat3;
  constructor(H: Mat3) {
    this.H = H;
    this.Hinv = mat3Inv(H);
  }
  pxToPlane(px: Vec2): Vec2 {
    return mat3Apply(this.H, px);
  }
  planeToPx(pl: Vec2): Vec2 {
    return mat3Apply(this.Hinv, pl);
  }
}

export function projectPath(cam: CameraRuntime, worldPath: Vec3[]): (Vec2 | null)[] {
  return worldPath.map((w) => projectWorld(cam, w));
}

export { mat3Mul };
