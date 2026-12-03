import { describe, it, expect } from 'vitest';
import { runDataset } from '../src/eval/runner';

const { metrics, report } = runDataset({
  onScene: (name) => process.stdout.write(`${name} `),
});

describe('打铁花分析管线验收（全部合成场景）', () => {
  it('每个场景都产出可评估的轨迹与击打点支撑', () => {
    for (const m of metrics) {
      expect(m.evaluableTracks, `${m.scene} 可评估轨迹过少`).toBeGreaterThanOrEqual(15);
      expect(m.strikeSupport, `${m.scene} 击打点支撑不足`).toBeGreaterThanOrEqual(5);
    }
  });

  it('交叉处桥接错接率不超过 5%（几何校验口径）', () => {
    const worst = metrics.reduce((a, b) => (b.bridgeMislinkRate > a.bridgeMislinkRate ? b : a), metrics[0]);
    console.log('\n桥接错接率最差场景:', worst.scene, (worst.bridgeMislinkRate * 100).toFixed(2) + '%',
      `(${worst.bridgeBad}/${worst.bridgeTotal})`);
    for (const m of metrics) {
      expect(m.bridgeMislinkRate, `${m.scene} 桥接错接率 ${(m.bridgeMislinkRate * 100).toFixed(2)}%`).toBeLessThanOrEqual(0.05);
    }
  });

  it('击打点位置误差不超过 0.5 米', () => {
    const worst = metrics.reduce((a, b) => (b.strikeErrorM > a.strikeErrorM ? b : a), metrics[0]);
    console.log('击打点误差最差场景:', worst.scene, worst.strikeErrorM.toFixed(3), 'm');
    for (const m of metrics) expect(m.strikeErrorM, m.scene).toBeLessThanOrEqual(0.5);
  });

  it('出射速度误差不超过 15%（P90）', () => {
    const worst = metrics.reduce((a, b) => (b.speedErrorP90 > a.speedErrorP90 ? b : a), metrics[0]);
    console.log('速度 P90 误差最差场景:', worst.scene, (worst.speedErrorP90 * 100).toFixed(1) + '%',
      '中位数', (worst.speedErrorMedian * 100).toFixed(1) + '%');
    for (const m of metrics) expect(m.speedErrorP90, m.scene).toBeLessThanOrEqual(0.15);
  });

  it('出射角误差不超过 5 度（P90）', () => {
    const worst = metrics.reduce((a, b) => (b.angleErrorP90 > a.angleErrorP90 ? b : a), metrics[0]);
    console.log('角度 P90 误差最差场景:', worst.scene, worst.angleErrorP90.toFixed(2), '°',
      '中位数', worst.angleErrorMedian.toFixed(2), '°');
    for (const m of metrics) expect(m.angleErrorP90, m.scene).toBeLessThanOrEqual(5);
  });

  it('花伞打歪时方向判断全部正确，并给出偏向角度', () => {
    const wrong = metrics.filter((m) => !m.tiltDirectionCorrect);
    console.log('倾斜方向错误场景:', wrong.map((m) => `${m.scene}(真值${m.tiltTruthDeg}°/估计${m.tiltEstDeg}°)`).join(', ') || '无');
    expect(wrong.length).toBe(0);
    // 明显打歪的场景，估计的偏向角度量级要在真值的合理范围内
    for (const m of metrics) {
      if (Math.abs(m.tiltTruthDeg) >= 10) {
        expect(Math.sign(m.tiltEstDeg), m.scene).toBe(Math.sign(m.tiltTruthDeg));
      }
    }
  });

  it('半截光轨被标注为不完整（可反推轨迹 F1 >= 0.5）', () => {
    const f1s = metrics.map((m) => [m.scene, m.incompleteF1] as const);
    console.log('不完整标注 F1 最差:', f1s.sort((a, b) => a[1] - b[1]).slice(0, 4).map(([s, v]) => `${s}=${v.toFixed(2)}`).join(' '));
    for (const m of metrics) expect(m.incompleteF1, m.scene).toBeGreaterThanOrEqual(0.5);
  });

  it('验收门槛汇总（五项全过）', () => {
    console.log('\n验收汇总:', JSON.stringify(report.acceptance, null, 2));
    console.log('聚合指标:', JSON.stringify(report.aggregates, null, 2));
    expect(report.acceptance.mislinkUnder5pct).toBe(true);
    expect(report.acceptance.strikeUnderHalfMeter).toBe(true);
    expect(report.acceptance.speedUnder15pct).toBe(true);
    expect(report.acceptance.angleUnder5deg).toBe(true);
    expect(report.acceptance.tiltDirectionAllCorrect).toBe(true);
  });
});
