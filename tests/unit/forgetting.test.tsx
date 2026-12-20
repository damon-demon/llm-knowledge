import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ForgetExplorer, { ForgetPlot } from '../../src/components/viz/ForgetExplorer';
import {
  CF_LAM_INIT,
  CF_LAM_STEPS,
  CF_P0,
  CF_S,
  CF_TARGET_INIT,
  CF_TARGET_NAMES,
  CFX,
  cfKL,
  cfMix,
  cfPct,
  cfProj,
  cfReadouts,
  cfStar,
  cfSuccess,
  cfTarget,
  cfxBase,
  cfxH,
  cfxX,
} from '../../src/lib/forgetting';

const render = (t: number, lam: number) => renderToStaticMarkup(<ForgetPlot target={t} lam={lam} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const close = (a: readonly number[], b: readonly number[]) => a.forEach((x, j) => expect(x).toBeCloseTo(b[j], 12));
const LAMS = Array.from({ length: CF_LAM_STEPS + 1 }, (_, k) => k / CF_LAM_STEPS);

describe('the toy answers', () => {
  it('eight answers whose base probabilities sum to 1, answers 2, 5 and 7 right with 36% between them', () => {
    expect(CF_P0).toHaveLength(8);
    expect(CF_P0.reduce((s, x) => s + x, 0)).toBeCloseTo(1, 12);
    expect(CF_S).toEqual([1, 4, 6]);
    expect(cfSuccess(CF_P0)).toBeCloseTo(0.36, 12);
    expect(() => cfSuccess([0.5, 0.5])).toThrow('a distribution over 2 answers, not 8');
  });

  it('KL(p‖q) sums p log(p/q), skips p = 0, is infinite where q = 0 < p and depends on the order', () => {
    expect(cfKL(CF_P0, CF_P0)).toBe(0);
    const a = cfTarget(0);
    expect(cfKL(a, CF_P0)).toBeCloseTo(-Math.log(0.2), 12);
    expect(cfKL(CF_P0, a)).toBe(Infinity);
    const u = cfTarget(3);
    // 两个方向不一样
    expect(cfKL(cfMix(u, 0.5), CF_P0)).not.toBeCloseTo(cfKL(CF_P0, cfMix(u, 0.5)), 3);
    expect(() => cfKL(CF_P0, [1])).toThrow('a distribution over 1 answers, not 8');
  });

  it('the five targets: one answer, uniform on S, and the base restricted to S and renormalised', () => {
    expect(CF_TARGET_NAMES).toEqual(['答案 2', '答案 5', '答案 7', '均匀', '按底座']);
    expect(cfTarget(0)).toEqual([0, 1, 0, 0, 0, 0, 0, 0]);
    expect(cfTarget(1)).toEqual([0, 0, 0, 0, 1, 0, 0, 0]);
    expect(cfTarget(2)).toEqual([0, 0, 0, 0, 0, 0, 1, 0]);
    expect(cfTarget(3)).toEqual([0, 1 / 3, 0, 0, 1 / 3, 0, 1 / 3, 0]);
    const star = cfStar();
    close(star, [0, 0.2 / 0.36, 0, 0, 0.1 / 0.36, 0, 0.06 / 0.36, 0]);
    expect(cfTarget(4)).toEqual(star);
    expect(cfSuccess(star)).toBeCloseTo(1, 12);
    expect(cfKL(star, CF_P0)).toBeCloseTo(-Math.log(0.36), 12);
    expect(() => cfTarget(5)).toThrow('target 5 out of range');
    expect(() => cfTarget(-1)).toThrow('target -1 out of range');
  });

  it('the mixture is (1 − λ)π₀ + λ·target in probabilities, the base at λ = 0 and the target at λ = 1', () => {
    for (let i = 0; i < 5; i++) {
      expect(cfMix(cfTarget(i), 0)).toEqual([...CF_P0]);
      close(cfMix(cfTarget(i), 1), cfTarget(i));
    }
    // 在概率上插值：λ = 0.5 是两者的平均（在 log 概率上插值的话，S 外的回答不会只减半）
    close(cfMix(cfTarget(0), 0.5), CF_P0.map((x, j) => (x + cfTarget(0)[j]) / 2));
    expect(() => cfMix(cfTarget(0), -0.1)).toThrow('lambda = -0.1 must be in [0, 1]');
    expect(() => cfMix(cfTarget(0), 1.1)).toThrow('lambda = 1.1 must be in [0, 1]');
    expect(() => cfMix([1], 0.5)).toThrow('a distribution over 1 answers, not 8');
  });

  it('every target gives the success 36% + 64%·λ, the same for both rows', () => {
    for (let i = 0; i < 5; i++)
      for (const lam of LAMS) {
        expect(cfSuccess(cfMix(cfTarget(i), lam))).toBeCloseTo(0.36 + 0.64 * lam, 12);
        expect(cfSuccess(cfProj(lam))).toBeCloseTo(0.36 + 0.64 * lam, 12);
      }
  });

  it('the KL-minimal row scales S up and the rest down by the base proportions and has the least KL at its success', () => {
    for (const lam of LAMS) {
      const p = cfProj(lam);
      const s = 0.36 + 0.64 * lam;
      close(
        p,
        CF_P0.map((x, j) => (CF_S.includes(j) ? (s * x) / 0.36 : ((1 - s) * x) / 0.64)),
      );
      // 闭式：KL 等于两点分布 (s, 1 − s) 对 (0.36, 0.64) 的 KL
      const bin = s * Math.log(s / 0.36) + (s < 1 ? (1 - s) * Math.log((1 - s) / 0.64) : 0);
      expect(cfKL(p, CF_P0)).toBeCloseTo(bin, 12);
      for (let i = 0; i < 5; i++) expect(cfKL(cfMix(cfTarget(i), lam), CF_P0)).toBeGreaterThanOrEqual(cfKL(p, CF_P0) - 1e-12);
    }
  });

  it('the readouts at λ = 1 for the five targets, at λ = 0.5 and at the start of training', () => {
    expect([0, 1, 2, 3, 4].map((i) => cfReadouts(i, 1))).toEqual(
      ['1.609', '2.303', '2.813', '1.143', '1.022'].map((klSft) => ({ succ: '100.0%', klProj: '1.022', klSft, floor: '1.022' })),
    );
    expect(cfReadouts(0, 0.5)).toEqual({ succ: '68.0%', klProj: '0.211', klSft: '0.382', floor: '1.022' });
    expect(cfReadouts(2, 0.3)).toEqual({ succ: '55.2%', klProj: '0.076', klSft: '0.361', floor: '1.022' });
    expect(cfReadouts(4, 0.4)).toEqual({ succ: '61.6%', klProj: '0.135', klSft: '0.135', floor: '1.022' });
    expect(cfReadouts(0, 0)).toEqual({ succ: '36.0%', klProj: '0.000', klSft: '0.000', floor: '1.022' });
    expect(cfPct(0.808)).toBe('80.8%');
  });

  it('no readout or bar label of the 55 slider positions lies near a rounding midpoint', () => {
    let worst = 1;
    const check = (x: number, dec: number) => {
      const u = x * 10 ** dec;
      worst = Math.min(worst, Math.abs(u - Math.floor(u) - 0.5));
    };
    for (let i = 0; i < 5; i++)
      for (const lam of LAMS) {
        const sft = cfMix(cfTarget(i), lam);
        const proj = cfProj(lam);
        check(100 * cfSuccess(sft), 1);
        check(cfKL(sft, CF_P0), 3);
        check(cfKL(proj, CF_P0), 3);
        for (const j of CF_S) {
          check(100 * sft[j], 1);
          check(100 * proj[j], 1);
        }
      }
    // 最近的一个离中点 0.004 个末位（均匀、λ = 0.3 时 SFT 的 KL）
    expect(worst).toBeGreaterThan(1e-3);
  });
});

describe('ForgetPlot', () => {
  it('three rows of eight bars, the nine bars of S in the accent with their percentages, and the keys', () => {
    const html = render(0, 0.5);
    expect(count(html, /class="cfx__bar /g)).toBe(24);
    expect(count(html, /class="cfx__bar cfx__bar--s"/g)).toBe(9);
    expect(count(html, /class="cfx__bar cfx__bar--o"/g)).toBe(15);
    // 图例的两个色块
    expect(count(html, /class="cfx__swatch cfx__bar--[so]"/g)).toBe(2);
    expect([...html.matchAll(/class="cfx__val"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['20.0', '10.0', '6.0', '37.8', '18.9', '11.3', '60.0', '5.0', '3.0']);
    expect([...html.matchAll(/class="cfx__name"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['底座 π₀', 'KL 最小解', 'SFT']);
    expect([...html.matchAll(/class="cfx__col( cfx__col--s)?"[^>]*>([^<]*)</g)].map((m) => `${m[2]}${m[1] ? '*' : ''}`)).toEqual(['1', '2*', '3', '4', '5*', '6', '7*', '8']);
    // 底座一行没有 key；KL 最小解、SFT 两行各一组（含透明的大矩形），读数各一行
    expect(count(html, /data-hl="proj"/g)).toBe(2);
    expect(count(html, /data-hl="sft"/g)).toBe(2);
    expect(count(html, /data-hl="succ"/g)).toBe(1);
    expect(count(html, /class="cfx__hit"/g)).toBe(2);
    expect(html).toContain('<g class="cfx__bars cfx__bars--base">');
    // 图例：主色的色块挨着「新任务认为对的回答」，灰的挨着「其他回答」
    expect(html).toContain('<rect class="cfx__swatch cfx__bar--s" x="4" y="186" width="10" height="8"></rect><text class="cfx__name cfx__name--key" x="18" y="194">新任务认为对的回答（2、5、7）</text>');
    expect(html).toContain('<rect class="cfx__swatch cfx__bar--o" x="210" y="186" width="10" height="8"></rect><text class="cfx__name cfx__name--key" x="224" y="194">其他回答</text>');
  });

  it('the readout rows carry their keys and the numbers', () => {
    const html = render(0, 0.5);
    expect([v(html, 'succ'), v(html, 'klproj'), v(html, 'klsft')]).toEqual(['68.0%', '0.211', '0.382']);
    expect(html).toMatch(/<p class="cfx__row-read" data-hl="succ">新任务的成功率（两行一样）：<b data-v="succ">68.0%<\/b>，底座是 36.0%<\/p>/);
    expect(html).toMatch(/<p class="cfx__row-read" data-hl="proj">KL 最小解的 KL\(π‖π₀\)：<b data-v="klproj">0.211<\/b>，成功率到 100% 时是 −log π₀\(S\) = 1.022<\/p>/);
    expect(html).toMatch(/<p class="cfx__row-read" data-hl="sft">SFT 的 KL\(π‖π₀\)：<b data-v="klsft">0.382<\/b><\/p>/);
  });

  it('the bar heights follow the probabilities: the SFT row at λ = 0.5 towards answer 2', () => {
    const html = render(0, 0.5);
    const sft = html.slice(html.indexOf('cfx__row--2'));
    expect([...sft.matchAll(/class="cfx__bar [^"]*" data-j="\d" x="[\d.]+" y="[\d.]+" width="25" height="([\d.]+)"/g)].map((m) => Number(m[1]))).toEqual([5, 24, 3, 2.4, 2, 1.6, 1.2, 0.8]);
    expect(cfxH(1)).toBe(CFX.PH);
  });

  it('the geometry: eight slots from x = 76, rows 54 apart, the legend inside the board', () => {
    expect([cfxX(0), cfxX(7)]).toEqual([83, 356]);
    expect([cfxBase(0), cfxBase(1), cfxBase(2)]).toEqual([64, 118, 172]);
    expect(cfxX(7) + CFX.BAR).toBeLessThan(CFX.W);
    expect(cfxBase(0) - CFX.PH - 4).toBeGreaterThan(CFX.HEAD_Y);
    expect(CFX.LEGEND_Y).toBeLessThan(CFX.H);
    expect(() => cfxX(8)).toThrow('answer 8 out of range');
    expect(() => cfxBase(3)).toThrow('row 3 out of range');
  });

  it('the explorer starts at answer 2 and λ = 1.0, with the two slider labels', () => {
    const html = renderToStaticMarkup(<ForgetExplorer />);
    expect([CF_TARGET_INIT, CF_LAM_INIT]).toEqual([0, 10]);
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['SFT 目标', '进度 λ']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['答案 2', '1.0']);
    expect(html).toContain('data-target="0" data-lam="1"');
    expect([v(html, 'succ'), v(html, 'klproj'), v(html, 'klsft')]).toEqual(['100.0%', '1.022', '1.609']);
    expect(html).toContain('示意');
    expect(html).toContain('RL&#x27;s Razor 预测遗忘的经验规律用的是新任务提示上的 KL(π₀‖π)');
  });
});
