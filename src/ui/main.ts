/**
 * 四页面应用主控：导入→分离→拟合→分析。
 * 重计算通过 Web Worker 在后台线程执行；Worker 不可用时回退到主线程内核。
 */
import './styles.css';
import { state, resetAnalysis } from './state';
import {
  drawRaw, drawSkeleton, drawBlobs, drawTracks, drawStrike, drawFitCurves,
} from './render';
import { binarize, zhangSuen } from '../extraction/imageProc';
import { linkTracksFromSkeleton } from '../extraction/linker';
import { runPipeline, analyzeStability, invertApply } from '../core/analyzer';
import { findHomography, mat3Apply } from '../core/math2d';
import { scenePresets } from '../synth/scene';
import { generateScene } from '../synth/generator';
import { buildCamera, gravityUpVector } from '../core/camera';
import type { AnalysisResult, CalibrationPoint, RawImage } from '../core/types';
import type { AnalyzeRequest, AnalyzeResponse } from '../workers/analysis.worker';

const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;

// ---------- 标签页切换 ----------
document.querySelectorAll<HTMLButtonElement>('.tab').forEach((tab) => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach((t) => t.classList.remove('active'));
    document.querySelectorAll('.page').forEach((p) => p.classList.remove('active'));
    tab.classList.add('active');
    $(`page-${tab.dataset.page}`).classList.add('active');
  });
});

// ---------- 场景下拉 ----------
const sceneSelect = $<HTMLSelectElement>('sceneSelect');
scenePresets().forEach((c) => {
  const opt = document.createElement('option');
  opt.value = c.name;
  opt.textContent = c.name;
  sceneSelect.appendChild(opt);
});

// ---------- 图像文件导入 ----------
$<HTMLInputElement>('fileInput').addEventListener('change', async (e) => {
  const file = (e.target as HTMLInputElement).files?.[0];
  if (!file) return;
  const bmp = await createImageBitmap(file);
  const canvas = document.createElement('canvas');
  canvas.width = bmp.width; canvas.height = bmp.height;
  canvas.getContext('2d')!.drawImage(bmp, 0, 0);
  const imgData = canvas.getContext('2d')!.getImageData(0, 0, bmp.width, bmp.height);
  loadImage({
    width: bmp.width, height: bmp.height,
    data: imgData.data, labelMap: undefined,
  }, bmp, false);
});

// ---------- 合成演示场景 ----------
$<HTMLButtonElement>('btnSynthetic').addEventListener('click', () => {
  const cfg = scenePresets().find((c) => c.name === sceneSelect.value) ?? scenePresets()[0];
  const gt = generateScene(cfg);
  const cam = buildCamera(cfg.camera);
  // 合成场景自带标定与重力方向
  state.calibration = gt.calibration;
  state.gravityUp = gravityUpVector(cam);
  state.isSynthetic = true;
  loadImage(gt.image, null, true, gt.calibration);
  $('#importInfo').textContent =
    `合成场景：${cfg.name}（快门 ${cfg.shutterSec}s，${cfg.sparkCount} 颗铁花）\n` +
    `真值击打点像素：(${gt.strikePx.x.toFixed(1)}, ${gt.strikePx.y.toFixed(1)})`;
});

function loadImage(img: RawImage, bmp: ImageBitmap | null, synthetic: boolean,
  calibration?: CalibrationPoint[]): void {
  resetAnalysis();
  state.rawImage = img;
  state.imageBitmap = bmp;
  state.isSynthetic = synthetic;
  if (calibration) state.calibration = calibration;
  else if (!state.calibration.length) state.calibration = defaultCalibration(img);
  const canvas = $<HTMLCanvasElement>('importCanvas');
  drawRaw(canvas, img);
  $('#importInfo').textContent += `\n图像尺寸：${img.width}×${img.height}，标定点 ${state.calibration.length} 个`;
}

/** 无显中标定时，用图像四角附近的默认标定（演示用，真实使用应点选花棚） */
function defaultCalibration(img: RawImage): CalibrationPoint[] {
  const w = img.width, h = img.height;
  return [
    { px: { x: w * 0.2, y: h * 0.85 }, world: { x: -4, y: -1.6 } },
    { px: { x: w * 0.8, y: h * 0.85 }, world: { x: 4, y: -1.6 } },
    { px: { x: w * 0.2, y: h * 0.25 }, world: { x: -4, y: 0.9 } },
    { px: { x: w * 0.8, y: h * 0.25 }, world: { x: 4, y: 0.9 } },
  ];
}

$<HTMLButtonElement>('btnCalibHint').addEventListener('click', () => {
  if (!state.rawImage) return;
  state.calibration = defaultCalibration(state.rawImage);
  $('#importInfo').textContent += '\n已应用花棚默认标定点（可在代码中替换为交互式点选）。';
});

// ---------- Worker 客户端 ----------
let worker: Worker | null = null;
function getWorker(): Worker | null {
  try {
    if (!worker) worker = new Worker(new URL('../workers/analysis.worker.ts', import.meta.url), { type: 'module' });
    return worker;
  } catch {
    return null;
  }
}

async function runAnalysisAsync(useOpenCV: boolean): Promise<AnalysisResult> {
  if (!state.rawImage) throw new Error('请先导入图像');
  const req: AnalyzeRequest = {
    image: state.rawImage,
    calibration: state.calibration,
    gravityUp: state.gravityUp,
    useOpenCV,
  };
  const w = getWorker();
  if (w) {
    return new Promise((resolve, reject) => {
      const handler = (ev: MessageEvent<AnalyzeResponse>): void => {
        w.removeEventListener('message', handler);
        ev.data.ok ? resolve(ev.data.result!) : reject(new Error(ev.data.error));
      };
      w.addEventListener('message', handler);
      w.postMessage(req);
    });
  }
  // 主线程回退
  const skel = zhangSuen(binarize(state.rawImage!));
  return runPipeline({
    width: state.rawImage!.width,
    height: state.rawImage!.height,
    calibration: state.calibration,
    skeleton: skel,
    gravityUp: state.gravityUp,
  });
}

// ---------- 页面 2：分离 ----------
$<HTMLButtonElement>('btnRunExtract').addEventListener('click', async () => {
  if (!state.rawImage) return;
  const info = $('#extractInfo');
  info.textContent = '正在分离光轨…';
  // 分离阶段先在主线程快速跑骨架+链接（轻量），分析在 Worker
  state.skeleton = zhangSuen(binarize(state.rawImage));
  const H = findHomography(state.calibration.map((c) => c.px), state.calibration.map((c) => c.world));
  state.link = linkTracksFromSkeleton(state.skeleton, {
    toPlane: (p) => mat3Apply(H, p),
    strikePx: state.result?.strike.px ?? inferStrike(state.skeleton),
  });
  renderExtract();
  info.textContent =
    `链接光轨 ${state.link.trackPixels.length} 条，交叉团 ${state.link.junctionBlobs.length} 个，` +
    `桥接 ${state.link.bridgeTotal} 座，几何坏桥 ${state.link.bridgeBad} 座 ` +
    `（错接率 ${(state.link.bridgeMislinkRate * 100).toFixed(2)}%）`;
});

function inferStrike(skel: { width: number; height: number }): { x: number; y: number } {
  return { x: skel.width / 2, y: skel.height / 2 };
}

function renderExtract(): void {
  if (!state.rawImage || !state.skeleton || !state.link) return;
  const canvas = $<HTMLCanvasElement>('extractCanvas');
  drawRaw(canvas, state.rawImage);
  if (($<HTMLInputElement>('showSkeleton')).checked) drawSkeleton(canvas, state.skeleton);
  if (($<HTMLInputElement>('showBlobs')).checked) drawBlobs(canvas, state.link);
  if (($<HTMLInputElement>('showTracks')).checked) drawTracks(canvas, state.link);
}
['showSkeleton', 'showTracks', 'showBlobs'].forEach((id) => $(id).addEventListener('change', renderExtract));

// ---------- 页面 3：拟合/反推 ----------
$<HTMLButtonElement>('btnRunFit').addEventListener('click', async () => {
  if (!state.rawImage) return;
  $('#fitInfo').textContent = 'Worker 中拟合抛物线并反推出射参数…';
  const result = await runAnalysisAsync(false);
  state.result = result;
  renderFit();
  const launched = result.tracks.filter((t) => t.launch);
  $('#fitInfo').textContent =
    `拟合轨迹 ${result.tracks.length} 条，成功反推出射参数 ${launched.length} 条，` +
    `半截(不完整) ${result.tracks.filter((t) => t.incomplete).length} 条\n` +
    `击打点误差（合成真值对照）、速度/角度见分析页。`;
});

function renderFit(): void {
  if (!state.rawImage || !state.result) return;
  const canvas = $<HTMLCanvasElement>('fitCanvas');
  drawRaw(canvas, state.rawImage);
  if (($<HTMLInputElement>('showFit')).checked) drawFitCurves(canvas, state.result);
  if (($<HTMLInputElement>('showStrike')).checked) drawStrike(canvas, state.result);
}
['showFit', 'showStrike'].forEach((id) => $(id).addEventListener('change', renderFit));

// ---------- 页面 4：花伞分析 + 多棒稳定性 ----------
$<HTMLButtonElement>('btnRunAnalysis').addEventListener('click', () => {
  if (!state.result) { $('#umbrellaStats').textContent = '请先在第 3 页运行拟合。'; return; }
  renderUmbrella(state.result);
  const canvas = $<HTMLCanvasElement>('analysisCanvas');
  drawRaw(canvas, state.rawImage!);
  drawFitCurves(canvas, state.result);
  drawStrike(canvas, state.result);
});

function renderUmbrella(r: AnalysisResult): void {
  const u = r.umbrella;
  const card = (k: string, v: string, cls = ''): string =>
    `<div class="stat"><div class="k">${k}</div><div class="v ${cls}">${v}</div></div>`;
  $('#umbrellaStats').innerHTML = [
    card('平均张角(倾斜)', `${u.meanTiltDeg.toFixed(1)}°`, 'acc'),
    card('倾斜方向', u.tiltDirection, u.meanTiltDeg === 0 ? '' : 'bad'),
    card('张角跨度(开度)', `${u.openingDeg.toFixed(1)}°`),
    card('平均最高点', `${u.meanApex.toFixed(2)} m`),
    card('平均速率', `${u.meanSpeed.toFixed(2)} m/s`),
    card('左/右轨迹', `${u.leftCount} / ${u.rightCount}`),
    card('击打误差', `${r.strike.plane.x.toFixed(2)} m`, Math.abs(r.strike.plane.x) <= 0.5 ? 'good' : 'bad'),
    card('桥接错接率', `${(r.bridgeMislinkRate * 100).toFixed(2)}%`, r.bridgeMislinkRate <= 0.05 ? 'good' : 'bad'),
  ].join('');
  // 出射参数明细表
  const rows = r.tracks.filter((t) => t.launch).slice(0, 25).map((t) => `
    <tr><td>${t.id}</td><td>${t.launch!.speed.toFixed(2)}</td><td>${t.launch!.angleFromHorizontal.toFixed(1)}°</td>
    <td>${t.launch!.tiltFromVertical.toFixed(1)}°</td><td>${t.launch!.apex.toFixed(2)}</td>
    <td>${t.incomplete ? '半截' : '完整'}</td></tr>`).join('');
  $('#stabilityInfo').innerHTML =
    `<table><tr><th>轨迹</th><th>速率 m/s</th><th>出射角</th><th>张角</th><th>最高点 m</th><th>完整性</th></tr>${rows}</table>`;
}

$<HTMLButtonElement>('btnAddPerformer').addEventListener('click', () => {
  if (!state.result) return;
  state.performerResults.push(state.result);
  renderStability();
});
$<HTMLButtonElement>('btnClearPerformer').addEventListener('click', () => {
  state.performerResults = [];
  renderStability();
});

function renderStability(): void {
  if (state.performerResults.length < 1) {
    $('#stabilityInfo').innerHTML += '<p>加入多棒后在此显示叠合稳定性。</p>';
    return;
  }
  const stab = analyzeStability('当前打花人', state.performerResults);
  const el = document.createElement('div');
  el.innerHTML = `<hr><b>多棒稳定性（${stab.swings} 棒）</b><br>` +
    `稳定性评分：<b>${stab.stabilityScore}/100</b>（${stab.verdict}）<br>` +
    `平均倾斜 ${stab.tiltMean.toFixed(1)}°（标准差 ${stab.tiltStd.toFixed(1)}°），` +
    `开度标准差 ${stab.openingStd.toFixed(1)}°，高度标准差 ${stab.apexStd.toFixed(2)}m`;
  $('#stabilityInfo').appendChild(el);
}

// 暴露供调试
export { invertApply };
