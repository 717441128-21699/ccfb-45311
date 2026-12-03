/**
 * 全流程共享的数据结构。
 */
import { Vec2, Mat3 } from './math2d';
import { ParabolaFit, LaunchSolution } from './physics';
import { Vec3 } from './camera';

/** 8 位 RGBA 光栅图像；labelMap 为合成数据携带的逐像素真值光轨 id（-1 表示背景） */
export interface RawImage {
  width: number;
  height: number;
  data: Uint8ClampedArray;
  labelMap?: Int32Array;
}

/** 单颗铁花的真值（合成数据） */
export interface SparkGroundTruth {
  id: number;
  /** 世界坐标初速度（米/秒） */
  v0World: Vec3;
  /** 分析平面（正面）分量初速度，米/秒：x 水平、y 竖直 */
  v0Frontal: Vec2;
  /** 真值出射角（相对水平面，度） */
  angleDeg: number;
  /** 相对竖直方向的带符号张角（度，右正左负） */
  tiltFromVerticalDeg: number;
  /** 产生时刻（秒，击打瞬间为 0） */
  birthTime: number;
  /** 熄灭时刻（秒） */
  deathTime: number;
  /** 是否在落地前熄灭（半截光轨） */
  incomplete: boolean;
  /** 曝光窗口内实际被拍到的像素路径 */
  pixelPath: Vec2[];
  /** 曝光内可见时长（秒） */
  visibleDuration: number;
}

/** 花棚标定已知点：像素坐标 + 世界（分析平面米制，y 向上）坐标 */
export interface CalibrationPoint {
  px: Vec2;
  world: Vec2;
}

/** 合成照片的完整真值包 */
export interface SyntheticGroundTruth {
  image: RawImage;
  sparks: SparkGroundTruth[];
  /** 击打点世界坐标 */
  strikeWorld: Vec3;
  /** 击打点像素坐标 */
  strikePx: Vec2;
  /** 花棚标定用已知点 */
  calibration: CalibrationPoint[];
  /** 花伞整体真值 */
  umbrella: UmbrellaGroundTruth;
  /** 相机滚转（度） */
  cameraRollDeg: number;
  shutterSec: number;
  sceneName: string;
}

export interface UmbrellaGroundTruth {
  /** 平均带符号张角（度）：正为偏右 */
  meanTiltDeg: number;
  /** 张角跨度（5%–95% 分位，度） */
  openingDeg: number;
  /** 平均最高点（米） */
  meanApex: number;
  /** 平均速率（米/秒） */
  meanSpeed: number;
  /** 左半/右半铁花数量 */
  leftCount: number;
  rightCount: number;
}

/** 骨架图上的节点 */
export type NodeKind = 'endpoint' | 'junction' | 'normal';

export interface SkeletonNode {
  id: number;
  x: number;
  y: number;
  kind: NodeKind;
}

/** 两个特征节点之间的一段骨架分支 */
export interface SkeletonBranch {
  id: number;
  /** 端点节点 id（endpoint 或 junction） */
  a: number;
  b: number;
  /** 从 a 到 b 的有序像素（含端点） */
  pixels: Vec2[];
  /** a 端切线方向（单位向量，沿 a→b） */
  tangentA: Vec2;
  /** b 端切线方向（单位向量，沿 a→b） */
  tangentB: Vec2;
}

export interface SkeletonGraph {
  nodes: SkeletonNode[];
  branches: SkeletonBranch[];
  /** 节点 id → 相邻分支 id */
  incident: Map<number, number[]>;
}

/** 链接完成后的一条光轨 */
export interface ExtractedTrack {
  id: number;
  /** 有序像素（从靠近击打端到远端） */
  pixels: Vec2[];
  /** 分析平面米制坐标 */
  planePoints: Vec2[];
  fit?: ParabolaFit;
  launch?: LaunchSolution;
  /** 是否判定为不完整（半截） */
  incomplete: boolean;
  /** 不完整原因 */
  incompleteReason?: string;
  /** 拟合内点比例 */
  fitInlierRatio?: number;
  /** 合成数据评估时匹配到的真值 id */
  matchedTruthId?: number;
  /** 像素中占主导的真值标签（合成数据评估用） */
  dominantLabel?: number;
  /** 异源像素比例（合成数据评估用） */
  foreignPixelRatio?: number;
}

export interface StrikeEstimate {
  /** 分析平面坐标（米） */
  plane: Vec2;
  /** 像素坐标 */
  px: Vec2;
  /** 参与交汇的轨迹数 */
  support: number;
  /** 交汇点散布（米，RMS） */
  spread: number;
}

export interface UmbrellaAnalysis {
  /** 花伞整体带符号倾斜角（度，正=偏右），即平均张角 */
  meanTiltDeg: number;
  /** 倾斜方向的中文描述 */
  tiltDirection: string;
  /** 张角跨度（度） */
  openingDeg: number;
  /** 平均最高点（米） */
  meanApex: number;
  /** 平均出射速率（米/秒） */
  meanSpeed: number;
  /** 左右对称性指标（0 完全对称，正数偏右） */
  symmetryScore: number;
  leftCount: number;
  rightCount: number;
  /** 有效样本数 */
  sampleCount: number;
}

/** 多棒（多张照片）稳定性分析 */
export interface StabilityAnalysis {
  performerId: string;
  swings: number;
  /** 各棒平均倾斜角（度） */
  tiltMean: number;
  tiltStd: number;
  /** 各棒张角（度） */
  openingMean: number;
  openingStd: number;
  /** 各棒平均高度（米） */
  apexMean: number;
  apexStd: number;
  /** 稳定性总评（0-100，越高越稳） */
  stabilityScore: number;
  verdict: string;
}

export interface AnalysisResult {
  tracks: ExtractedTrack[];
  strike: StrikeEstimate;
  umbrella: UmbrellaAnalysis;
  homography: Mat3;
  gravityAngleRad: number;
  imageWidth: number;
  imageHeight: number;
  /** 交叉处桥接质量（错接率主验收量） */
  bridgeTotal: number;
  bridgeBad: number;
  bridgeMislinkRate: number;
}
