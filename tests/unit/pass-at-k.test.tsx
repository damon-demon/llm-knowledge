import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { PassKCurves } from '../../src/components/viz/PassKExplorer';
import { coverageLimit, crossing, evidence, passAtK, passAtKPlugin, passCurve, PK, PK_BASE, PK_GROUP, pkFmt, pkPath, pkX, pkY, sharpen } from '../../src/lib/pass-at-k';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const choose = (n: number, k: number) => {
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return r;
};

describe('passAtK', () => {
  it('k = 1 gives c/n; c = 0 gives 0; fewer than k wrong samples gives 1', () => {
    expect(passAtK(10, 3, 1)).toBeCloseTo(0.3, 12);
    expect(passAtK(200, 7, 1)).toBeCloseTo(7 / 200, 12);
    expect(passAtK(10, 0, 5)).toBe(0);
    expect(passAtK(10, 3, 8)).toBe(1);
  });
  it('the product form equals 1 − C(n−c, k)/C(n, k)', () => {
    for (const [n, c, k] of [[10, 3, 5], [20, 4, 7], [30, 1, 29], [16, 10, 3]]) expect(passAtK(n, c, k)).toBeCloseTo(1 - choose(n - c, k) / choose(n, k), 12);
    // passk-estimator：n = 10、c = 3、k = 5
    expect(pkFmt(passAtK(10, 3, 5))).toBe('0.917');
    expect(pkFmt(passAtKPlugin(10, 3, 5))).toBe('0.832');
  });
});

describe('toy RL', () => {
  it('evidence crosses one half at p = 1 − 2^(−1/G)', () => {
    const pStar = 1 - 0.5 ** (1 / PK_GROUP);
    expect(pStar).toBeCloseTo(0.083, 3);
    expect(evidence(pStar)).toBeCloseTo(0.5, 12);
  });
  it('sharpening raises the solved problems, lowers the rarely solved ones, and leaves p = 0 at 0', () => {
    const rl = sharpen(PK_BASE, 1.5);
    expect(rl.slice(0, 6).every((p, i) => p > PK_BASE[i])).toBe(true);
    expect(rl.slice(6, 10).every((p, i) => p < PK_BASE[i + 6])).toBe(true); // 0.08 也在阈值 0.083 以下
    expect(rl.slice(10)).toEqual([0, 0]);
    const lifted = sharpen(PK_BASE, 1.5, true);
    expect(lifted.slice(0, 10).every((p, i) => p > PK_BASE[i])).toBe(true);
    expect(lifted.slice(10)).toEqual([0, 0]);
    expect(sharpen(PK_BASE, 0)).toEqual(PK_BASE.map((p) => (p === 0 ? 0 : expect.closeTo(p, 12))));
  });
  it('the initial setting: RL wins at k = 1, loses at k = 64, and the curves cross near k = 8', () => {
    const rl = sharpen(PK_BASE, 1.5);
    expect(pkFmt(passCurve(PK_BASE, 1))).toBe('0.275');
    expect(pkFmt(passCurve(rl, 1))).toBe('0.370');
    expect(pkFmt(passCurve(PK_BASE, 64))).toBe('0.760');
    expect(pkFmt(passCurve(rl, 64))).toBe('0.689');
    const k = crossing(PK_BASE, rl)!;
    expect(k.toFixed(1)).toBe('8.1');
    expect(passCurve(rl, k)).toBeCloseTo(passCurve(PK_BASE, k), 9);
    expect(passCurve(rl, 8)).toBeGreaterThan(passCurve(PK_BASE, 8));
    expect(passCurve(rl, 9)).toBeLessThan(passCurve(PK_BASE, 9));
  });
  it('no crossing without sharpening or when the rarely solved problems are lifted too; both curves end at the coverage', () => {
    expect(crossing(PK_BASE, sharpen(PK_BASE, 0))).toBeNull();
    expect(crossing(PK_BASE, sharpen(PK_BASE, 1.5, true))).toBeNull();
    expect(crossing(PK_BASE, sharpen(PK_BASE, 3))!.toFixed(1)).toBe('7.6');
    expect(Math.round(crossing(PK_BASE, sharpen(PK_BASE, 1.5, false, 16))!)).toBe(17); // 阈值由组大小决定
    expect(coverageLimit(PK_BASE)).toBeCloseTo(10 / 12, 12);
    expect(passCurve(sharpen(PK_BASE, 1.5, true), 1024)).toBeCloseTo(10 / 12, 3);
  });
  it('the curves and the axes fit the board', () => {
    expect(pkX(1)).toBe(PK.X0);
    expect(pkX(1024)).toBe(PK.X1);
    expect(pkY(0)).toBe(PK.Y0);
    expect(pkY(1)).toBe(PK.Y1);
    expect(pkPath(PK_BASE).split(' L')).toHaveLength(81);
  });
});

describe('PassKCurves', () => {
  it('initial: the readouts, the crossing marker and the linked rows', () => {
    const html = renderToStaticMarkup(<PassKCurves lam={1.5} log2k={6} rescue={false} />);
    expect(html).toContain('<div class="pkx" data-mode="sharpen">');
    expect(html).toContain('<b data-v="base1">0.275</b>，RL <b data-v="rl1">0.370</b>');
    expect(html).toContain('<p class="pkx__row" data-pkx="k" data-hl="rl">pass@64：底座 <b data-v="basek">0.760</b>，RL <b data-v="rlk">0.689</b></p>');
    expect(html).toContain('<p class="pkx__row" data-pkx="cross" data-hl="cross">交叉点：k ≈ <b data-v="cross">8.1</b></p>');
    expect(html).toContain('<b data-v="limit">0.833</b>');
    expect(count(html, /data-hl="rl"/g)).toBe(2);
    expect(count(html, /data-hl="cross"/g)).toBe(2);
    expect(html).toContain(`<g class="pkx__rl" data-hl="rl"><path class="pkx__hit" d="${pkPath(sharpen(PK_BASE, 1.5))}"></path>`);
    expect(count(html, /class="pkx__hit"/g)).toBe(2);
    expect(html).not.toContain('<!-- -->');
  });
  it('lifting the rarely solved problems too removes the crossing marker', () => {
    const html = renderToStaticMarkup(<PassKCurves lam={1.5} log2k={6} rescue={true} />);
    expect(html).toContain('data-mode="rescue"');
    expect(html).toContain('交叉点：<b data-v="cross">没有</b>（RL 处处不低于底座）');
    expect(html).not.toContain('pkx__crossline');
    expect(html).toContain('<b data-v="rlk">0.828</b>');
    expect(renderToStaticMarkup(<PassKCurves lam={0} log2k={0} rescue={false} />)).toContain('（λ = 0，两条曲线重合）');
    expect(html).not.toContain('<!-- -->');
  });
});
