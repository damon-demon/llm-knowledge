import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { SsmScanPlot } from '../../src/components/viz/SsmScanExplorer';
import { aOf, cellX, cellY, crossBox, crosses, deltas, dOf, GRID, SS, SS_A, SS_D, SS_T, ssMask, ssMode, zoh } from '../../src/lib/ssm-scan';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('ssm-scan data', () => {
  it('the sliders start at A = −0.5 and Δ₄ = 2; every other token has Δ = 0.5', () => {
    expect([aOf(SS_A.initial), dOf(SS_D.initial)]).toEqual([-0.5, 2]);
    expect([aOf(SS_A.min), aOf(SS_A.max), dOf(SS_D.min), dOf(SS_D.max)]).toEqual([-0.1, -2, 0, 4]);
    expect(deltas(2)).toEqual([0.5, 0.5, 0.5, 2, 0.5, 0.5, 0.5, 0.5]);
  });
  it('ZOH: a = exp(ΔA) and b̄ = (exp(ΔA) − 1) / A; Δ = 0 skips the token, a small Δ gives b̄ ≈ Δ', () => {
    const z = zoh(2, -0.5);
    expect(z.a).toBeCloseTo(Math.exp(-1), 12);
    expect(z.b).toBeCloseTo((1 - Math.exp(-1)) / 0.5, 12);
    expect(z.b.toFixed(3)).toBe('1.264');
    expect(zoh(0, -0.5).a).toBe(1);
    expect(Math.abs(zoh(0, -0.5).b)).toBe(0);
    // 一阶近似 b̄ ≈ ΔB 只在 Δ 很小时成立；Δ = 2 时差得很远
    expect(zoh(1e-4, -0.5).b).toBeCloseTo(1e-4, 8);
    expect(Math.abs(zoh(2, -0.5).b - 2)).toBeGreaterThan(0.5);
  });
  it('the mask is lower triangular, 1 on the diagonal, and 1-semiseparable: L[i][j] = L[i][k] · L[k][j]', () => {
    const L = ssMask(-0.5, 2);
    for (let i = 0; i < SS_T; i++) {
      expect(L[i][i]).toBe(1);
      for (let j = i + 1; j < SS_T; j++) expect(L[i][j]).toBeNull();
      for (let j = 0; j <= i; j++) for (let k = j; k <= i; k++) expect(L[i][j]!).toBeCloseTo(L[i][k]! * L[k][j]!, 12);
    }
    expect(L[1][0]).toBeCloseTo(Math.exp(-0.25), 12);
    expect(L[3][2]).toBeCloseTo(Math.exp(-1), 12); // 只乘上 a₄
    expect(L[7][0]!.toFixed(3)).toBe('0.082'); // exp(−0.5 × (6 × 0.5 + 2))
  });
  it('Δ₄ = 0 lets the state pass token 4 unchanged; a large Δ₄ with A = −2 clears the first three tokens', () => {
    const skip = ssMask(-0.5, 0);
    expect(skip[3][2]).toBe(1);
    expect(skip[7][0]!).toBeCloseTo(Math.exp(-0.5 * 3), 12);
    const reset = ssMask(-2, 4);
    for (let i = 0; i < SS_T; i++) for (let j = 0; j <= i; j++) if (crosses(i, j)) expect(reset[i][j]!).toBeLessThan(1e-3);
    expect(reset[7][3]!).toBeCloseTo(Math.exp(-2 * 2), 12); // 第 4 列不乘 a₄
  });
  it('the cells through token 4 are rows 4–8 by columns 1–3, and the mode text follows Δ₄', () => {
    let n = 0;
    for (let i = 0; i < SS_T; i++) for (let j = 0; j <= i; j++) if (crosses(i, j)) n += 1;
    expect(n).toBe(15);
    expect(crosses(3, 2)).toBe(true);
    expect(crosses(3, 3)).toBe(false);
    expect(crosses(2, 0)).toBe(false);
    expect(ssMode(0, 1)).toContain('被跳过');
    expect(ssMode(4, zoh(4, -2).a)).toContain('重新开始');
    expect(ssMode(4, zoh(4, -2).a)).toContain('Δ₄·|A| 很大');
    expect(ssMode(1.5, zoh(1.5, -2).a)).toContain('重新开始'); // e^{-3} ≈ 0.0498 < 0.05
    expect(ssMode(2, zoh(2, -0.5).a)).toContain('忘得越多');
    expect(ssMode(1.25, zoh(1.25, -2).a)).toContain('忘得越多'); // e^{-2.5} ≈ 0.082
  });
  it('the grid and its outline fit in the board', () => {
    expect(GRID).toBe(158);
    expect(cellX(SS_T - 1) + SS.CELL).toBe(SS.X0 + GRID);
    expect(SS.W - (SS.X0 + GRID)).toBe(SS.X0);
    expect(cellY(SS_T - 1) + SS.CELL).toBeLessThanOrEqual(SS.H - 4);
    const b = crossBox();
    expect(b).toEqual({ x: cellX(0) - 2, y: cellY(3) - 2, w: 62, h: 102 });
    expect(b.y + b.h).toBe(SS.Y0 + GRID + 2);
  });
});

describe('SsmScanPlot', () => {
  it('draws 36 cells of the mask, 28 masked cells, the outline and the readouts at the initial setting', () => {
    const out = renderToStaticMarkup(<SsmScanPlot A={-0.5} d4={2} />);
    expect(out).toContain('<div class="ssx" data-a="-0.5" data-d4="2">');
    expect(count(out, /class="viz-heat__cell" /g)).toBe(36);
    expect(count(out, /class="viz-heat__cell viz-heat__cell--masked"/g)).toBe(28);
    expect(count(out, /data-hl="mask"/g)).toBe(36);
    expect(out).toContain('data-i="7" data-j="0" data-w="0.082"');
    expect(out).toContain('<rect class="ssx__cross" data-hl="scan" x="38" y="80" width="62" height="102" rx="3"></rect>');
    expect(out).toContain('<p class="ssx__row" data-hl="zoh">a₄ = exp(Δ₄·A) = <b data-v="a4">0.368</b>，b̄₄ = <b data-v="b4">1.264</b></p>');
    expect(out).toContain('<p class="ssx__row" data-hl="scan">第 8 个状态里第 1 个输入还剩 L₈₁ = <b data-v="far">0.082</b></p>');
    expect(out).toContain('<p class="ssx__mode" data-v="mode">Δ₄ 越大，前 3 个 token 忘得越多，第 4 个 token 的输入权重 b̄₄ 越大</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('Δ₄ = 0: a₄ = 1.000, b̄₄ = 0.000 and token 4 is skipped', () => {
    const out = renderToStaticMarkup(<SsmScanPlot A={-0.5} d4={0} />);
    expect(out).toContain('<b data-v="a4">1.000</b>');
    expect(out).toContain('<b data-v="b4">0.000</b>');
    expect(out).toContain('<b data-v="far">0.223</b>');
    expect(out).toContain('被跳过');
  });
});
