/** 画布叠加渲染：原图、骨架、交叉团、链接光轨、拟合抛物线、击打点 */
import type { AnalysisResult, ExtractedTrack, RawImage } from '../core/types';
import type { Vec2 } from '../core/math2d';
import type { LinkResult } from '../extraction/linker';
import type { BinaryMask } from '../extraction/imageProc';
import { pointOnFit } from '../core/physics';

const PALETTE = [
  '#ff6b6b', '#feca57', '#48dbfb', '#1dd1a1', '#5f27cd',
  '#ff9ff3', '#54a0ff', '#00d2d3', '#ff9f43', '#a29bfe',
];

export function colorFor(i: number): string {
  return PALETTE[i % PALETTE.length];
}

export function drawRaw(canvas: HTMLCanvasElement, img: RawImage): void {
  canvas.width = img.width;
  canvas.height = img.height;
  const ctx = canvas.getContext('2d')!;
  const imageData = new ImageData(new Uint8ClampedArray(img.data), img.width, img.height);
  ctx.putImageData(imageData, 0, 0);
}

export function drawSkeleton(canvas: HTMLCanvasElement, skel: BinaryMask): void {
  const ctx = canvas.getContext('2d')!;
  ctx.save();
  ctx.fillStyle = '#7cf';
  for (let y = 0; y < skel.height; y++) {
    for (let x = 0; x < skel.width; x++) {
      if (skel.data[y * skel.width + x]) ctx.fillRect(x, y, 1, 1);
    }
  }
  ctx.restore();
}

export function drawBlobs(canvas: HTMLCanvasElement, link: LinkResult): void {
  const ctx = canvas.getContext('2d')!;
  ctx.save();
  ctx.strokeStyle = '#e8a33d';
  ctx.lineWidth = 1.5;
  for (const b of link.junctionBlobs) {
    ctx.beginPath();
    ctx.arc(b.x, b.y, b.r, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.restore();
}

export function drawTracks(canvas: HTMLCanvasElement, link: LinkResult): void {
  const ctx = canvas.getContext('2d')!;
  ctx.save();
  link.trackPixels.forEach((track, i) => {
    if (track.length < 2) return;
    ctx.strokeStyle = colorFor(i);
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(track[0].x, track[0].y);
    for (const p of track) ctx.lineTo(p.x, p.y);
    ctx.stroke();
  });
  ctx.restore();
}

export function drawStrike(canvas: HTMLCanvasElement, result: AnalysisResult): void {
  const ctx = canvas.getContext('2d')!;
  ctx.save();
  const p = result.strike.px;
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(p.x, p.y, 8, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(p.x - 12, p.y); ctx.lineTo(p.x + 12, p.y);
  ctx.moveTo(p.x, p.y - 12); ctx.lineTo(p.x, p.y + 12);
  ctx.stroke();
  ctx.fillStyle = '#fff';
  ctx.font = '13px sans-serif';
  ctx.fillText('击打点', p.x + 12, p.y - 8);
  ctx.restore();
}

export function drawFitCurves(canvas: HTMLCanvasElement, result: AnalysisResult): void {
  const ctx = canvas.getContext('2d')!;
  const H = result.homography;
  ctx.save();
  ctx.lineWidth = 2;
  result.tracks.forEach((track: ExtractedTrack, i: number) => {
    if (!track.fit) return;
    const pts = fitToPixelPolyline(track, H, result);
    if (pts.length < 2) return;
    ctx.strokeStyle = track.incomplete ? '#e05d5d' : colorFor(i);
    ctx.setLineDash(track.incomplete ? [5, 4] : []);
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (const p of pts) ctx.lineTo(p.x, p.y);
    ctx.stroke();
  });
  ctx.restore();
}

function fitToPixelPolyline(track: ExtractedTrack, H: number[], result: AnalysisResult): Vec2[] {
  // 复用 analyzer 的像素折线（内部做单应逆变换）
  return fitCurveToPixels(track, H, result);
}

// 延迟引入避免循环依赖
import { invertApply } from '../core/analyzer';
function fitCurveToPixels(track: ExtractedTrack, _H: number[], result: AnalysisResult): Vec2[] {
  const out: Vec2[] = [];
  const xs = track.planePoints.map((p) => p.x);
  const ys = track.planePoints.map((p) => p.y);
  const uMin = Math.min(...(track.fit!.kind === 'yfx' ? xs : ys));
  const uMax = Math.max(...(track.fit!.kind === 'yfx' ? xs : ys));
  for (let i = 0; i <= 30; i++) {
    const u = uMin + ((uMax - uMin) * i) / 30;
    const plane = pointOnFit(track.fit!, u);
    out.push(invertApply(result.homography, plane));
  }
  return out;
}
