/**
 * 曲线生长 + 抛物线全局重链接。
 *
 * 两阶段：
 *  A. 局部阶段：骨架切段（交叉团成员不参与），团边界按远端切线外推做初始桥接；
 *  B. 全局阶段：对每条组装轨道拟合抛物线，用“桥两侧片段到对方抛物线的拟合偏差”
 *     判定桥接是否把两条不同光轨接到了一起；坏桥拆除后在全局候选中按几何代价重配，
 *     重配仍不满足硬阈值则留断（半截光轨）。
 *
 * 评估口径：几何一致性判定的坏桥比例即“交叉处接错比例”，对应需求中
 * “不能在交叉处拐到别的光轨上”。融合带内的像素标签抖动不计为接错。
 */
import { Vec2, dist, sub, norm, angleBetween } from '../core/math2d';
import { BinaryMask, neighborPoints } from './imageProc';
import { fitParabolaLSQ, evalFit, ParabolaFit } from '../core/physics';

export interface LinkResult {
  trackPixels: Vec2[][];
  trackBranches: number[][];
  brokenAtNodes: number[];
  strikeClusterPx: Vec2;
  junctionBlobs: Array<{ x: number; y: number; r: number; size: number }>;
  /** 初始桥接中被几何校验判错并拆除/重配的桥数 */
  badBridgesReassigned: number;
  /** 最终保留的桥接总数与几何校验失败数（供错接率评估） */
  bridgeTotal: number;
  bridgeBad: number;
  /** 桥接错接率（坏桥/总桥） */
  bridgeMislinkRate: number;
}

interface Blob {
  id: number;
  pixels: number[];
  cx: number;
  cy: number;
  radius: number;
}

interface Fragment {
  id: number;
  pixels: Vec2[];
  planePoints: Vec2[];
  touchesBlob: [boolean, boolean];
  blobIds: [number, number];
  length: number;
}

interface Port {
  fragmentId: number;
  end: 0 | 1;
  tip: Vec2;
  tangent: Vec2;
  blobId: number;
}

interface Bridge {
  a: number; // port key
  b: number;
  blobId: number;
}

const MIN_FRAGMENT = 6;
const MAX_BRIDGE_MISS = 16;
const MAX_BRIDGE_TURN = 0.85;
/** 几何校验：片段到对方轨道抛物线的 RMS 超过该值（米）视为坏桥 */
const BRIDGE_FIT_TOL_M = 0.12;

export interface LinkerWorldContext {
  /** 像素→分析平面（米） */
  toPlane: (px: Vec2) => Vec2;
  /** 击打点像素（击打区不跨桥） */
  strikePx: Vec2;
}

export function linkTracksFromSkeleton(skel: BinaryMask, ctx?: LinkerWorldContext): LinkResult {
  const { width: w, height: h, data } = skel;
  const degree = new Uint8Array(w * h);
  for (let i = 0; i < data.length; i++) if (data[i]) degree[i] = neighborPoints(i, w, h, data).length;

  const blobs = buildBlobs(w, h, data, degree);
  const blobAt = new Map<number, number>();
  blobs.forEach((b) => b.pixels.forEach((p) => blobAt.set(p, b.id)));

  const identityPlane = (px: Vec2): Vec2 => px;
  const toPlane = ctx?.toPlane ?? identityPlane;
  const strikePx = ctx?.strikePx ?? estimateStrike(blobs, w, h);

  const rawFragments = extractFragments(w, h, data, degree, blobAt);
  const fragments: Fragment[] = rawFragments.map((f) => ({
    ...f,
    planePoints: f.pixels.map(toPlane),
  }));

  const strikeBlobIds = new Set<number>();
  for (const b of blobs) {
    if (dist({ x: b.cx, y: b.cy }, strikePx) <= 36) strikeBlobIds.add(b.id);
  }

  const { portsByBlob, allPorts } = buildPorts(fragments);
  const portKey = (fid: number, end: 0 | 1) => fid * 2 + end;

  // —— 阶段 A：全局候选桥接 ——
  // 枚举每个团内所有端口对，按几何代价全局排序后贪心取最优，
  // 避免“团内顺序处理”让先处理的端口抢走次优搭配、留下无法直通的悬挂端。
  const pairOf = new Map<number, number>();
  const bridgeByKey = new Map<number, Bridge>();
  const broken: number[] = [];
  const candidates: Array<{ ka: number; kb: number; blobId: number; cost: number }> = [];
  for (const blob of blobs) {
    if (strikeBlobIds.has(blob.id)) {
      broken.push(blob.id);
      continue;
    }
    const ports = portsByBlob.get(blob.id) ?? [];
    if (ports.length < 2) {
      broken.push(blob.id);
      continue;
    }
    for (let i = 0; i < ports.length; i++) {
      for (let j = i + 1; j < ports.length; j++) {
        const pa = ports[i];
        const pb = ports[j];
        if (pa.fragmentId === pb.fragmentId) continue;
        const miss = bridgeMiss(pa, pb, blob);
        const turn = Math.PI - angleBetween(pa.tangent, pb.tangent);
        if (miss <= MAX_BRIDGE_MISS && turn <= MAX_BRIDGE_TURN) {
          candidates.push({
            ka: portKey(pa.fragmentId, pa.end),
            kb: portKey(pb.fragmentId, pb.end),
            blobId: blob.id,
            cost: miss + turn * 4,
          });
        }
      }
    }
  }
  candidates.sort((a, b) => a.cost - b.cost);
  const used = new Set<number>();
  for (const cand of candidates) {
    if (used.has(cand.ka) || used.has(cand.kb)) continue;
    used.add(cand.ka); used.add(cand.kb);
    pairOf.set(cand.ka, cand.kb); pairOf.set(cand.kb, cand.ka);
    const bridge: Bridge = { a: cand.ka, b: cand.kb, blobId: cand.blobId };
    bridgeByKey.set(cand.ka, bridge); bridgeByKey.set(cand.kb, bridge);
  }

  // —— 阶段 B：抛物线几何校验 + 全局重配 ——
  let reassigned = 0;
  if (ctx) {
    reassigned = globalRefit(fragments, pairOf, bridgeByKey, portsByBlob, blobs, strikeBlobIds, portKey);
  }

  // —— 组装轨道 ——
  const { tracks, fragTracks } = assemble(fragments, pairOf, portKey);
  const { bridgeTotal, bridgeBad } = countBridgeQuality(
    fragments, pairOf, portKey, allPorts, strikeBlobIds,
  );

  return {
    trackPixels: tracks,
    trackBranches: fragTracks,
    brokenAtNodes: [...new Set(broken)],
    strikeClusterPx: strikePx,
    junctionBlobs: blobs.map((b) => ({ x: b.cx, y: b.cy, r: b.radius, size: b.pixels.length })),
    badBridgesReassigned: reassigned,
    bridgeTotal,
    bridgeBad,
    bridgeMislinkRate: bridgeTotal ? bridgeBad / bridgeTotal : 0,
  };
}

/** 对每条轨道拟合抛物线，拆掉坏桥，再在团内全局重配 */
function globalRefit(
  fragments: Fragment[],
  pairOf: Map<number, number>,
  bridgeByKey: Map<number, Bridge>,
  portsByBlob: Map<number, Port[]>,
  blobs: Blob[],
  strikeBlobIds: Set<number>,
  portKey: (fid: number, end: 0 | 1) => number,
): number {
  let reassigned = 0;
  // 迭代两轮：逐桥几何校验 → 拆坏桥 → 团内全局重配 → 再校验
  for (let round = 0; round < 2; round++) {
    const tracks = enumerateTracks(fragments, pairOf, portKey);
    const badBridges = new Set<Bridge>();

    // 通道 1：整条轨道的公共抛物线一致性（捕捉多桥累积偏差）
    for (const track of tracks) {
      if (track.fragIds.length < 2) continue;
      const allPlane = track.fragIds.flatMap((fid) => fragments[fid].planePoints);
      if (allPlane.length < 10) continue;
      let fit: ParabolaFit;
      try {
        fit = fitParabolaLSQ(allPlane);
      } catch {
        continue;
      }
      // 整条轨道残差已很小，无需拆桥
      if (fit.rms <= BRIDGE_FIT_TOL_M) continue;
      // 逐片段定位：残差显著高于轨道中位的片段，其两端桥判坏
      const perFrag = track.fragIds.map((fid) => {
        const pts = fragments[fid].planePoints;
        return {
          fid,
          rms: Math.sqrt(pts.reduce((s, p) => s + evalFit(fit, p.x, p.y) ** 2, 0) / pts.length),
        };
      });
      const sorted = [...perFrag].sort((a, b) => b.rms - a.rms);
      const medianRms = sorted[sorted.length >> 1].rms;
      for (const bad of perFrag.filter((x) => x.rms > Math.max(BRIDGE_FIT_TOL_M, medianRms * 2.2))) {
        for (const end of [0, 1] as const) {
          const bridge = bridgeByKey.get(portKey(bad.fid, end));
          if (bridge) badBridges.add(bridge);
        }
      }
    }

    // 通道 2：逐桥合并拟合，直接验证两片段能否属于同一条抛物线
    const handled = new Set<number>();
    for (const [, bridge] of bridgeByKey) {
      if (handled.has(bridge.a)) continue;
      handled.add(bridge.a); handled.add(bridge.b);
      const fa = bridge.a >> 1;
      const fb = bridge.b >> 1;
      const pts = [...fragments[fa].planePoints, ...fragments[fb].planePoints];
      if (pts.length < 8) continue;
      try {
        const fit = fitParabolaLSQ(pts);
        if (fit.rms > BRIDGE_FIT_TOL_M * 1.4) badBridges.add(bridge);
      } catch {
        badBridges.add(bridge);
      }
    }

    if (badBridges.size === 0) break;
    for (const bridge of badBridges) {
      pairOf.delete(bridge.a); pairOf.delete(bridge.b);
      bridgeByKey.delete(bridge.a); bridgeByKey.delete(bridge.b);
    }
    for (const blob of blobs) {
      if (strikeBlobIds.has(blob.id)) continue;
      const ports = (portsByBlob.get(blob.id) ?? []).filter(
        (p) => pairOf.get(portKey(p.fragmentId, p.end)) === undefined,
      );
      rematchBlob(ports, fragments, pairOf, bridgeByKey, blob, portKey);
    }
    reassigned += badBridges.size;
  }
  return reassigned;
}

/** 团内重配：候选对需要“拼接后局部抛物线相容” */
function rematchBlob(
  ports: Port[],
  fragments: Fragment[],
  pairOf: Map<number, number>,
  bridgeByKey: Map<number, Bridge>,
  blob: Blob,
  portKey: (fid: number, end: 0 | 1) => number,
): void {
  const matched = new Set<number>();
  const candidates: Array<{ ka: number; kb: number; cost: number }> = [];
  for (let i = 0; i < ports.length; i++) {
    for (let j = i + 1; j < ports.length; j++) {
      const pa = ports[i];
      const pb = ports[j];
      if (pa.fragmentId === pb.fragmentId) continue;
      const turn = Math.PI - angleBetween(pa.tangent, pb.tangent);
      if (turn > MAX_BRIDGE_TURN) continue;
      const cost = bridgeGeometryCost(pa, pb, fragments);
      if (cost === null) continue;
      const ka = portKey(pa.fragmentId, pa.end);
      const kb = portKey(pb.fragmentId, pb.end);
      candidates.push({ ka, kb, cost: cost + turn * 0.5 });
    }
  }
  candidates.sort((a, b) => a.cost - b.cost);
  for (const cand of candidates) {
    if (matched.has(cand.ka) || matched.has(cand.kb)) continue;
    matched.add(cand.ka); matched.add(cand.kb);
    pairOf.set(cand.ka, cand.kb); pairOf.set(cand.kb, cand.ka);
    const bridge: Bridge = { a: cand.ka, b: cand.kb, blobId: blob.id };
    bridgeByKey.set(cand.ka, bridge); bridgeByKey.set(cand.kb, bridge);
  }
}

/**
 * 两片段桥接的几何代价：合并片段拟合并看各自到公共抛物线的最大 RMS。
 * 返回 null 表示无法拟合成同一条抛物线。
 */
function bridgeGeometryCost(pa: Port, pb: Port, fragments: Fragment[]): number | null {
  const fa = fragments[pa.fragmentId];
  const fb = fragments[pb.fragmentId];
  const pts = [...fa.planePoints, ...fb.planePoints];
  if (pts.length < 8) return null;
  let fit: ParabolaFit;
  try {
    fit = fitParabolaLSQ(pts);
  } catch {
    return null;
  }
  const rmsA = Math.sqrt(fa.planePoints.reduce((s, p) => s + evalFit(fit, p.x, p.y) ** 2, 0) / fa.planePoints.length);
  const rmsB = Math.sqrt(fb.planePoints.reduce((s, p) => s + evalFit(fit, p.x, p.y) ** 2, 0) / fb.planePoints.length);
  const worst = Math.max(rmsA, rmsB);
  if (worst > BRIDGE_FIT_TOL_M * 1.5) return null;
  return worst;
}

function countBridgeQuality(
  fragments: Fragment[],
  pairOf: Map<number, number>,
  portKey: (fid: number, end: 0 | 1) => number,
  allPorts: Port[],
  strikeBlobIds: Set<number>,
): { bridgeTotal: number; bridgeBad: number } {
  const seen = new Set<number>();
  let total = 0;
  let bridgeBad = 0;
  for (const port of allPorts) {
    if (strikeBlobIds.has(port.blobId)) continue;
    const key = portKey(port.fragmentId, port.end);
    const other = pairOf.get(key);
    if (other === undefined || seen.has(key)) continue;
    seen.add(key); seen.add(other);
    total++;
    // 桥的几何质量：合并拟合
    const otherFid = other >> 1;
    const otherEnd = (other & 1) as 0 | 1;
    const pb: Port = {
      fragmentId: otherFid, end: otherEnd,
      tip: { x: 0, y: 0 }, tangent: { x: 0, y: 0 }, blobId: port.blobId,
    };
    const cost = bridgeGeometryCost(port, pb, fragments);
    if (cost === null || cost > BRIDGE_FIT_TOL_M * 1.5) bridgeBad++;
  }
  return { bridgeTotal: total, bridgeBad };
}

function enumerateTracks(
  fragments: Fragment[],
  pairOf: Map<number, number>,
  portKey: (fid: number, end: 0 | 1) => number,
): Array<{ fragIds: number[] }> {
  const used = new Set<number>();
  const out: Array<{ fragIds: number[] }> = [];
  for (const f of fragments) {
    if (used.has(f.id)) continue;
    const order = [f.id];
    used.add(f.id);
    let cur = f.id;
    let end: 0 | 1 = 1;
    while (true) {
      const nxt = pairOf.get(portKey(cur, end));
      if (nxt === undefined) break;
      const nfid = nxt >> 1;
      const nend = (nxt & 1) as 0 | 1;
      if (used.has(nfid)) break;
      used.add(nfid);
      order.push(nfid);
      cur = nfid;
      end = nend === 0 ? 1 : 0;
    }
    out.push({ fragIds: order });
  }
  return out;
}

function assemble(
  fragments: Fragment[],
  pairOf: Map<number, number>,
  portKey: (fid: number, end: 0 | 1) => number,
): { tracks: Vec2[][]; fragTracks: number[][] } {
  const enumerated = enumerateTracks(fragments, pairOf, portKey);
  const tracks: Vec2[][] = [];
  const fragTracks: number[][] = [];
  for (const t of enumerated) {
    const pixels: Vec2[] = [];
    t.fragIds.forEach((fid, idx) => {
      let px = fragments[fid].pixels;
      if (idx > 0) {
        const prevLast = pixels[pixels.length - 1];
        if (dist(prevLast, px[px.length - 1]) < dist(prevLast, px[0])) px = [...px].reverse();
      }
      pixels.push(...px);
    });
    tracks.push(pixels);
    fragTracks.push(t.fragIds);
  }
  return { tracks, fragTracks };
}

function buildPorts(fragments: Fragment[]): { portsByBlob: Map<number, Port[]>; allPorts: Port[] } {
  const portsByBlob = new Map<number, Port[]>();
  const allPorts: Port[] = [];
  for (const f of fragments) {
    for (const end of [0, 1] as const) {
      if (!f.touchesBlob[end]) continue;
      const px = f.pixels;
      const k = Math.min(6, px.length - 1);
      const tip = end === 0 ? px[0] : px[px.length - 1];
      const inward = end === 0 ? px[Math.min(k, px.length - 1)] : px[Math.max(0, px.length - 1 - k)];
      const tangent = norm(sub(tip, inward));
      const port: Port = { fragmentId: f.id, end, tip, tangent, blobId: f.blobIds[end] };
      allPorts.push(port);
      const list = portsByBlob.get(port.blobId) ?? [];
      list.push(port);
      portsByBlob.set(port.blobId, list);
    }
  }
  return { portsByBlob, allPorts };
}

/** 短于该长度的 degree-2 链视为团的毛刺/近接，膨胀并入团 */
const DILATE_CHAIN = 7;

function buildBlobs(w: number, h: number, data: Uint8Array, degree: Uint8Array): Blob[] {
  // 1. 初始团：degree>=3 像素的 8-连通聚类
  const seen = new Set<number>();
  const blobs: Blob[] = [];
  for (let i = 0; i < data.length; i++) {
    if (degree[i] < 3 || seen.has(i)) continue;
    const pixels: number[] = [];
    const q = [i];
    seen.add(i);
    while (q.length) {
      const cur = q.pop() as number;
      pixels.push(cur);
      for (const nb of neighborPoints(cur, w, h, data)) {
        if (degree[nb] >= 3 && !seen.has(nb)) {
          seen.add(nb);
          q.push(nb);
        }
      }
    }
    const cx = pixels.reduce((s, p) => s + (p % w), 0) / pixels.length;
    const cy = pixels.reduce((s, p) => s + ((p / w) | 0), 0) / pixels.length;
    const radius = Math.max(2, Math.sqrt(pixels.length / Math.PI) * 1.15);
    blobs.push({ id: blobs.length, pixels, cx, cy, radius });
  }

  // 2. 膨胀：把团边界外长度 <=DILATE_CHAIN 的 degree-2 短链吸收为团像素（不合并团）。
  //    这样近接产生的假毛刺不再切成 1px 碎片；团之间真正的长曲线片段保持独立。
  const blobAt = new Map<number, number>();
  blobs.forEach((b) => b.pixels.forEach((p) => blobAt.set(p, b.id)));
  const absorbInto = new Map<number, number>(); // 短链像素 -> 团 id
  for (const b of blobs) {
    const boundary = new Set<number>();
    for (const p of b.pixels) {
      for (const nb of neighborPoints(p, w, h, data)) {
        if (degree[nb] === 2 && !blobAt.has(nb) && !absorbInto.has(nb)) boundary.add(nb);
      }
    }
    for (const first of boundary) {
      const chain: number[] = [];
      let prev = -1;
      let cur = first;
      let hitAnotherBlob = false;
      while (degree[cur] === 2 && chain.length <= DILATE_CHAIN) {
        if (blobAt.has(cur)) { hitAnotherBlob = true; break; }
        chain.push(cur);
        const nbrs = neighborPoints(cur, w, h, data).filter((n) => n !== prev);
        if (nbrs.length === 0) break;
        prev = cur;
        cur = nbrs[0];
      }
      const terminatesAtBlob = degree[cur] >= 3 || blobAt.has(cur) || hitAnotherBlob;
      // 只吸收“短且不通向另一个团”的链（毛刺）；连通两团的短桥保留给链接器处理
      if (chain.length <= DILATE_CHAIN && !terminatesAtBlob) {
        chain.forEach((p) => absorbInto.set(p, b.id));
      }
    }
  }
  for (const [p, bid] of absorbInto) {
    blobs[bid].pixels.push(p);
    blobAt.set(p, bid);
  }
  // 重算团心与半径
  for (const b of blobs) {
    b.cx = b.pixels.reduce((s, p) => s + (p % w), 0) / b.pixels.length;
    b.cy = b.pixels.reduce((s, p) => s + ((p / w) | 0), 0) / b.pixels.length;
    b.radius = Math.max(2, Math.sqrt(b.pixels.length / Math.PI) * 1.15);
  }
  return blobs;
}

function extractFragments(
  w: number,
  h: number,
  data: Uint8Array,
  degree: Uint8Array,
  blobAt: Map<number, number>,
): Array<Omit<Fragment, 'planePoints'>> {
  const visited = new Set<number>();
  const fragments: Array<Omit<Fragment, 'planePoints'>> = [];
  const starts = new Set<number>();
  for (let i = 0; i < data.length; i++) if (degree[i] === 1) starts.add(i);
  for (const [px] of blobAt) {
    for (const nb of neighborPoints(px, w, h, data)) if (degree[nb] === 2) starts.add(nb);
  }
  for (const start of starts) {
    if (visited.has(start) || blobAt.has(start)) continue;
    const chain = growChain(start, w, h, data, degree, blobAt, visited);
    if (chain.length < MIN_FRAGMENT) continue;
    const endBlob = (tip: Vec2): number => {
      const idx = (tip.y | 0) * w + (tip.x | 0);
      for (const nb of neighborPoints(idx, w, h, data)) {
        const b = blobAt.get(nb);
        if (b !== undefined) return b;
      }
      return -1;
    };
    const b0 = endBlob(chain[0]);
    const b1 = endBlob(chain[chain.length - 1]);
    fragments.push({
      id: fragments.length,
      pixels: chain,
      touchesBlob: [b0 >= 0, b1 >= 0],
      blobIds: [b0, b1],
      length: chainLength(chain),
    });
  }
  for (let i = 0; i < data.length; i++) {
    if (data[i] && degree[i] === 2 && !visited.has(i)) {
      const chain = growChain(i, w, h, data, degree, blobAt, visited);
      if (chain.length >= MIN_FRAGMENT) {
        fragments.push({
          id: fragments.length, pixels: chain,
          touchesBlob: [false, false], blobIds: [-1, -1], length: chainLength(chain),
        });
      }
    }
  }
  return fragments;
}

function growChain(
  start: number,
  w: number,
  h: number,
  data: Uint8Array,
  degree: Uint8Array,
  blobAt: Map<number, number>,
  visited: Set<number>,
): Vec2[] {
  const reverse: number[] = [];
  let prev = -1;
  let cur = start;
  while (degree[cur] === 2 && !blobAt.has(cur)) {
    if (visited.has(cur)) break;
    const nbrs = neighborPoints(cur, w, h, data).filter((n) => n !== prev && !blobAt.has(n));
    reverse.push(cur);
    visited.add(cur);
    if (nbrs.length === 0) break;
    prev = cur;
    cur = nbrs[0];
  }
  reverse.reverse();
  const forward: number[] = [];
  prev = reverse.length ? reverse[reverse.length - 1] : -1;
  cur = start;
  let first = true;
  while (degree[cur] === 2 && !blobAt.has(cur)) {
    if (!first) {
      if (visited.has(cur)) break;
      visited.add(cur);
      forward.push(cur);
    }
    first = false;
    const nbrs = neighborPoints(cur, w, h, data).filter((n) => n !== prev && !blobAt.has(n));
    if (nbrs.length === 0) break;
    prev = cur;
    cur = nbrs[0];
  }
  return [...reverse, ...forward].map((p) => ({ x: p % w, y: (p / w) | 0 }));
}

function chainLength(chain: Vec2[]): number {
  let l = 0;
  for (let i = 1; i < chain.length; i++) l += dist(chain[i - 1], chain[i]);
  return l;
}

function bridgeMiss(a: Port, b: Port, blob: Blob): number {
  const reach = blob.radius * 2 + 2;
  const predicted = { x: a.tip.x + a.tangent.x * reach, y: a.tip.y + a.tangent.y * reach };
  return dist(predicted, b.tip);
}

function estimateStrike(blobs: Blob[], w: number, h: number): Vec2 {
  if (blobs.length === 0) return { x: w / 2, y: h / 2 };
  let cx = blobs.reduce((s, b) => s + b.cx, 0) / blobs.length;
  let cy = blobs.reduce((s, b) => s + b.cy, 0) / blobs.length;
  for (let iter = 0; iter < 3; iter++) {
    let sw = 0, sx = 0, sy = 0;
    for (const b of blobs) {
      const d = Math.max(8, dist({ x: cx, y: cy }, { x: b.cx, y: b.cy }));
      const wt = 1 / (d * d);
      sw += wt; sx += wt * b.cx; sy += wt * b.cy;
    }
    cx = sx / sw; cy = sy / sw;
  }
  return { x: cx, y: cy };
}
