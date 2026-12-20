import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import RejectionExplorer, { RejectionPlot } from '../../src/components/viz/RejectionExplorer';
import {
  RS_BAND_NAMES,
  RS_CAP_INIT,
  RS_CAPS,
  RS_EXTRA,
  RS_K_INIT,
  RS_KS,
  RS_P,
  RSX,
  rsBand,
  rsBandCounts,
  rsCappedMean,
  rsFmtCap,
  rsKeepProb,
  rsPow,
  rsPrompt,
  rsReadouts,
  rsShares,
  rsTotals,
  rsxBarX,
  rsxStack,
  rsxY,
} from '../../src/lib/rejection-sampling';

type Cap = number | null;
const render = (k: number, cap: Cap, resample: boolean) => renderToStaticMarkup(<RejectionPlot k={k} cap={cap} resample={resample} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const readouts = (html: string) => ['prompts', 'hard', 'kept', 'share', 'samples'].map((key) => v(html, key));
const HARD = RS_P.map((p, i) => [p, i] as const).filter(([p]) => p < 0.1).map(([, i]) => i);

/** 把 n 次采样的 2^n 种对错逐个列出来：返回 (答对的个数, 概率) */
function outcomes(p: number, n: number): [number, number][] {
  const out: [number, number][] = [];
  for (let m = 0; m < 1 << n; m++) {
    let pr = 1;
    let ok = 0;
    for (let i = 0; i < n; i++) {
      if ((m >> i) & 1) {
        pr *= p;
        ok++;
      } else pr *= 1 - p;
    }
    out.push([ok, pr]);
  }
  return out;
}
const cappedByEnum = (p: number, n: number, cap: Cap) => outcomes(p, n).reduce((a, [ok, pr]) => a + pr * Math.min(ok, cap ?? Infinity), 0);

describe('the toy prompts', () => {
  it('20 pass rates from 0.9 down to 0.02, five easy, seven medium and eight hard', () => {
    expect(RS_P).toHaveLength(20);
    expect([RS_P[0], RS_P[19]]).toEqual([0.9, 0.02]);
    for (let i = 1; i < 20; i++) expect(RS_P[i]).toBeLessThanOrEqual(RS_P[i - 1]);
    expect(rsBandCounts()).toEqual({ easy: 5, mid: 7, hard: 8 });
    // 档的边界：0.5 算易，0.1 算中，低于 0.1 才是难
    expect([rsBand(0.5), rsBand(0.4999), rsBand(0.1), rsBand(0.0999), rsBand(0)]).toEqual(['easy', 'mid', 'mid', 'hard', 'hard']);
    expect(HARD).toEqual([12, 13, 14, 15, 16, 17, 18, 19]);
    expect(RS_BAND_NAMES).toEqual({ easy: '易', mid: '中', hard: '难' });
    expect(() => rsBand(1.2)).toThrow('pass rate 1.2');
    expect(() => rsBand(-0.1)).toThrow('pass rate -0.1');
    expect(() => rsBand(Number.NaN)).toThrow('pass rate NaN');
    expect(rsBand(1)).toBe('easy');
    expect([RS_KS, RS_K_INIT, RS_CAPS, RS_CAP_INIT, RS_EXTRA]).toEqual([[1, 2, 4, 8, 16, 32, 64], 3, [1, 2, 4, 8, null], 4, 2]);
    expect(RS_CAPS.map(rsFmtCap)).toEqual(['1', '2', '4', '8', '不限']);
  });
});

describe('the expectations', () => {
  it('the keep probability is 1 − (1 − p)^n: p itself at n = 1, 0.81 at p = 0.1 and n = 16, not p^n or 1 − p^n', () => {
    for (const p of RS_P) expect(rsKeepProb(p, 1)).toBeCloseTo(p, 15);
    expect(rsKeepProb(0.1, 16).toFixed(4)).toBe('0.8147');
    // 循环乘出来的幂和 Math.pow 只差最后几位
    for (const p of [0.02, 0.3, 0.9]) for (const n of [1, 8, 64]) expect(rsKeepProb(p, n)).toBeCloseTo(1 - Math.pow(1 - p, n), 14);
    expect(rsKeepProb(0.5, 2)).toBe(0.75);
    expect(rsKeepProb(0.1, 2)).toBeCloseTo(0.19, 15);
    expect([rsKeepProb(0, 8), rsKeepProb(1, 8), rsKeepProb(0.3, 0)]).toEqual([0, 1, 0]);
    expect(rsPow(3, 4)).toBe(81);
    expect(rsPow(0, 0)).toBe(1);
    expect(() => rsKeepProb(-0.1, 2)).toThrow('pass rate -0.1');
    expect(() => rsKeepProb(1.1, 2)).toThrow('pass rate 1.1');
    expect(() => rsKeepProb(Number.NaN, 2)).toThrow('pass rate NaN');
    expect(() => rsKeepProb(0.5, 1.5)).toThrow('n = 1.5');
    expect(() => rsKeepProb(0.5, -1)).toThrow('n = -1');
  });

  it('the capped mean E[min(X, cap)] matches listing every outcome, is np without a cap and the keep probability at cap 1', () => {
    for (const p of [0, 0.03, 0.3, 0.9, 1])
      for (const n of [1, 3, 6, 10])
        for (const cap of [1, 2, 4, 8, null]) expect(rsCappedMean(p, n, cap)).toBeCloseTo(cappedByEnum(p, n, cap), 12);
    expect(rsCappedMean(0.3, 8, null)).toBeCloseTo(2.4, 14);
    expect(rsCappedMean(0.3, 8, 8)).toBe(rsCappedMean(0.3, 8, null));
    expect(rsCappedMean(0.3, 8, 2).toFixed(6)).toBe('1.687054');
    for (const p of RS_P) expect(rsCappedMean(p, 16, 1)).toBeCloseTo(rsKeepProb(p, 16), 14);
    // 上限越大留得越多，但不超过 np，也不超过上限
    for (const p of [0.05, 0.5]) {
      const m = [1, 2, 4, 8].map((c) => rsCappedMean(p, 32, c));
      for (let i = 1; i < 4; i++) expect(m[i]).toBeGreaterThan(m[i - 1]);
      for (const [i, c] of [1, 2, 4, 8].entries()) expect(m[i]).toBeLessThanOrEqual(Math.min(32 * p, c) + 1e-12);
    }
    expect(rsCappedMean(0.4, 0, 2)).toBe(0);
    expect(() => rsCappedMean(0.4, 4, 0)).toThrow('cap = 0');
    expect(() => rsCappedMean(0.4, 4, 1.5)).toThrow('cap = 1.5');
    expect(() => rsCappedMean(0.4, 4, Number.NaN)).toThrow('cap = NaN');
    expect(() => rsCappedMean(0.4, -1, 2)).toThrow('n = -1');
    expect(() => rsCappedMean(1.5, 4, 2)).toThrow('pass rate 1.5');
    expect(rsCappedMean(0.4, 1, 1)).toBe(0.4);
  });

  it('resampling draws 2k more only when the first k keep nothing; listing the 2^(3k) outcomes gives the same numbers', () => {
    for (const p of [0.05, 0.3, 0.8])
      for (const cap of [1, 2, null]) {
        const k = 2;
        let kept = 0;
        let samples = 0;
        let keep = 0;
        for (const [first, pr1] of outcomes(p, k)) {
          if (first > 0) {
            kept += pr1 * Math.min(first, cap ?? Infinity);
            samples += pr1 * k;
            keep += pr1;
            continue;
          }
          for (const [second, pr2] of outcomes(p, RS_EXTRA * k)) {
            kept += pr1 * pr2 * Math.min(second, cap ?? Infinity);
            samples += pr1 * pr2 * 3 * k;
            if (second > 0) keep += pr1 * pr2;
          }
        }
        const r = rsPrompt(p, k, cap, true);
        expect(r.kept).toBeCloseTo(kept, 12);
        expect(r.samples).toBeCloseTo(samples, 12);
        expect(r.keep).toBeCloseTo(keep, 12);
        expect(r.base).toBeCloseTo(rsKeepProb(p, k), 15);
      }
    // 不补采时，留下的概率就是第一轮的，采样数就是 k
    const off = rsPrompt(0.05, 8, null, false);
    expect([off.keep, off.samples]).toEqual([off.base, 8]);
    expect(off.kept).toBeCloseTo(0.4, 15);
    // 补采只会多留：留下的概率是 1 − (1 − p)^(3k)
    for (const p of RS_P) {
      const on = rsPrompt(p, 8, 1, true);
      expect(on.keep).toBeCloseTo(rsKeepProb(p, 24), 15);
      expect(on.keep).toBeGreaterThanOrEqual(on.base);
    }
    expect(() => rsPrompt(0.5, -1, null, false)).toThrow('k = -1');
    expect(() => rsPrompt(Number.NaN, 8, null, false)).toThrow('pass rate NaN');
    // k = 0 是允许的：什么都不采，补采也是 0 个
    expect(rsPrompt(0.5, 0, null, true)).toEqual({ p: 0.5, band: 'easy', base: 0, keep: 0, kept: 0, samples: 0 });
    // 什么都没留下时占比没有定义：k = 0，或者每道题的 p 都是 0
    for (const [k, ps] of [[0, RS_P], [8, [0]], [8, []]] as const) expect(() => rsTotals(k, null, false, ps), `${k} ${ps}`).toThrow('nothing is kept');
  });

  it('the hard share is over kept samples: 6.3% at every k without a cap, the same as over prompts only at cap 1', () => {
    const sumP = RS_P.reduce((a, p) => a + p, 0);
    const hardP = HARD.reduce((a, i) => a + RS_P[i], 0);
    for (const k of RS_KS) expect(rsTotals(k, null, false).hardShare).toBeCloseTo(hardP / sumP, 12);
    expect((100 * (hardP / sumP)).toFixed(1)).toBe('6.3');
    for (const k of RS_KS) {
      const t = rsTotals(k, 1, false);
      expect(t.hardShare).toBeCloseTo(t.hardPrompts / t.prompts, 12);
    }
    // 不设上限时两种算法差得很远：保留的样本里 6.3%，留下样本的题里 17.7%
    const t = rsTotals(8, null, false);
    expect((100 * t.hardShare).toFixed(1)).toBe('6.3');
    expect((100 * (t.hardPrompts / t.prompts)).toFixed(1)).toBe('17.7');
    expect(t.kept).toBeCloseTo(8 * sumP, 12);
    expect(t.samples).toBe(160);
    // ps 也是参数：两道题 0.5 和 0.05、各采 2 个，难题占 0.1 / 1.1
    expect(rsTotals(2, null, false, [0.5, 0.05]).hardShare).toBeCloseTo(0.1 / 1.1, 14);
    expect(rsBandCounts([0.5, 0.05])).toEqual({ easy: 1, mid: 0, hard: 1 });
    expect(t.rows).toHaveLength(20);
    expect(t.hardKept).toBeCloseTo(8 * hardP, 12);
    // 难题在留下样本的题里的份额随 k 变大，补采再往上推
    const byK = RS_KS.map((k) => rsTotals(k, 1, false).hardShare);
    for (let i = 1; i < byK.length; i++) expect(byK[i]).toBeGreaterThan(byK[i - 1]);
    for (const k of RS_KS) expect(rsTotals(k, 1, true).hardShare).toBeGreaterThan(rsTotals(k, 1, false).hardShare);
  });

  it('the readouts at the start and at the ends of the sliders (the same strings as sft_data_synthesis.py)', () => {
    expect(rsReadouts(8, null, false)).toEqual({ prompts: '12.9', hard: '2.3', kept: '42.9', share: '6.3%', samples: '160.0' });
    const table: [number, Cap, boolean, string[]][] = [
      [8, null, false, ['12.9', '2.3', '42.9', '6.3%', '160.0']],
      [8, null, true, ['16.7', '4.8', '49.8', '12.6%', '274.2']],
      [8, 1, false, ['12.9', '2.3', '12.9', '17.7%', '160.0']],
      [8, 2, false, ['12.9', '2.3', '21.8', '12.3%', '160.0']],
      [1, null, false, ['5.4', '0.3', '5.4', '6.3%', '20.0']],
      [1, 1, true, ['9.2', '1.0', '9.2', '10.5%', '49.3']],
      [4, 4, false, ['10.3', '1.3', '21.4', '6.3%', '80.0']],
      [16, 2, true, ['18.5', '6.5', '32.0', '28.3%', '468.6']],
      [32, 8, true, ['19.6', '7.6', '96.5', '16.3%', '799.5']],
      [64, 1, false, ['19.0', '7.0', '19.0', '37.0%', '1280.0']],
      [64, 1, true, ['20.0', '8.0', '20.0', '39.9%', '1402.9']],
      [64, null, true, ['20.0', '8.0', '346.3', '7.2%', '1402.9']],
    ];
    for (const [k, cap, rs, want] of table) expect(readouts(render(k, cap, rs)), `${k} ${cap} ${rs}`).toEqual(want);
  });

  it('no readout of the 70 slider positions lies near a rounding midpoint', () => {
    // 每道题的数两个孪生逐位一样；加总时 Python 的 sum 做补偿求和，总数只差在末几位（不到 1e-12）；离进位的中点远（最近的差末位的 0.01），保留一位小数时两边进得一样
    for (const k of RS_KS)
      for (const cap of RS_CAPS)
        for (const rs of [false, true]) {
          const t = rsTotals(k, cap, rs);
          for (const x of [t.prompts, t.hardPrompts, t.kept, 100 * t.hardShare, t.samples]) {
            const frac = (x * 10) % 1;
            expect(Math.abs(frac - 0.5), `${k} ${cap} ${rs} ${x}`).toBeGreaterThan(1e-3);
          }
        }
  });
});

describe('the plot', () => {
  it('20 bars of 7px in 10px slots, as tall as the keep probability; the axis runs from 0 to 1', () => {
    expect(rsxY(0)).toBe(RSX.TOP + RSX.PH);
    expect(rsxY(1)).toBe(RSX.TOP);
    expect(rsxY(0.5)).toBe(RSX.TOP + RSX.PH / 2);
    expect([rsxBarX(0), rsxBarX(19)]).toEqual([RSX.X0 + 1.5, RSX.X0 + 191.5]);
    expect(() => rsxY(1.01)).toThrow('value 1.01');
    expect(() => rsxY(-0.01)).toThrow('value -0.01');
    expect(() => rsxBarX(20)).toThrow('prompt 20');
    expect(() => rsxBarX(-1)).toThrow('prompt -1');
    expect(() => rsxBarX(1.5)).toThrow('prompt 1.5');
    const html = render(8, null, false);
    expect(count(html, /class="rsx__bar rsx__bar--/g)).toBe(20);
    expect(count(html, /class="rsx__bar rsx__bar--easy"/g)).toBe(5);
    expect(count(html, /class="rsx__bar rsx__bar--mid"/g)).toBe(7);
    expect(count(html, /class="rsx__bar rsx__bar--hard"/g)).toBe(8);
    const t = rsTotals(8, null, false);
    const y = rsxY(t.rows[19].base);
    expect(html).toContain(`<rect class="rsx__bar rsx__bar--hard" data-i="19" x="${rsxBarX(19)}" y="${y}" width="7" height="${Number((RSX.TOP + RSX.PH - y).toFixed(2))}"></rect>`);
    expect(html).toContain('<g class="rsx__bars" data-hl="keep">');
    // 柱高跟着 k 变：p = 0.02 在 k = 8 时是 14.9%，k = 64 时是 72.5%
    expect((RSX.TOP + RSX.PH - rsxY(rsTotals(64, null, false).rows[19].base)) / RSX.PH).toBeCloseTo(0.725, 2);
    expect((RSX.TOP + RSX.PH - y) / RSX.PH).toBeCloseTo(0.149, 2);
    expect(t.rows[18].base).toBe(t.rows[19].base);
    // 70 个设定下柱都从左到右不升，补采以后的高度也不升
    for (const k of RS_KS)
      for (const cap of RS_CAPS)
        for (const rs of [false, true]) {
          const rows = rsTotals(k, cap, rs).rows;
          for (let i = 1; i < 20; i++) {
            expect(rows[i].base, `${k} ${cap} ${rs} ${i}`).toBeLessThanOrEqual(rows[i - 1].base);
            expect(rows[i].keep, `${k} ${cap} ${rs} ${i}`).toBeLessThanOrEqual(rows[i - 1].keep);
          }
        }
    expect(html).not.toContain('<!--');
  });

  it('resampling adds a dashed piece on top of each bar and a legend entry, both on the resample key', () => {
    expect(render(8, null, false)).not.toContain('rsx__extra');
    const html = render(8, null, true);
    expect(count(html, /class="rsx__extra rsx__extra--/g)).toBe(20);
    expect(html).toContain('<g class="rsx__extras" data-hl="resample">');
    expect(html).toContain('<g class="rsx__key" data-hl="resample">');
    expect(html).toContain('补采以后多留下的');
    const r = rsTotals(8, null, true).rows[19];
    expect(html).toContain(`<rect class="rsx__extra rsx__extra--hard" data-i="19" x="${rsxBarX(19)}" y="${rsxY(r.keep)}" width="7" height="${Number((rsxY(r.base) - rsxY(r.keep)).toFixed(2))}"></rect>`);
    // k = 8 时容易的 5 道题第一轮几乎都留下了，补采的一截不到 1 个单位；难题的一截都在 10 个单位以上
    const rows = rsTotals(8, null, true).rows;
    for (const [i, q] of rows.entries()) {
      const h = rsxY(q.base) - rsxY(q.keep);
      if (q.band === 'easy') expect(h, `${i}`).toBeLessThan(1);
      if (q.band === 'hard') expect(h, `${i}`).toBeGreaterThan(10);
    }
    // 补采不改第一轮的柱
    expect(html).toContain(`y="${rsxY(r.base)}" width="7" height="${Number((RSX.TOP + RSX.PH - rsxY(r.base)).toFixed(2))}"`);
  });

  it('two stacked bars: the bands among the 20 prompts (25%, 35%, 40%) and among the kept samples; the hard pieces carry the hard key', () => {
    const t = rsTotals(8, null, false);
    const sh = rsShares(t);
    expect(sh.prompts).toEqual({ easy: 0.25, mid: 0.35, hard: 0.4 });
    expect(sh.kept.hard).toBe(t.hardShare);
    expect(sh.kept.easy + sh.kept.mid + sh.kept.hard).toBeCloseTo(1, 14);
    const segs = rsxStack(sh.prompts);
    expect(segs.map((s) => s.band)).toEqual(['easy', 'mid', 'hard']);
    expect(segs).toEqual([
      { band: 'easy', y: 133, h: 35 },
      { band: 'mid', y: 84, h: 49 },
      { band: 'hard', y: 28, h: 56 },
    ]);
    const kept = rsxStack(sh.kept);
    expect(kept[2].y).toBe(RSX.TOP);
    expect(kept.reduce((a, s) => a + s.h, 0)).toBeCloseTo(RSX.PH, 1);
    const html = render(8, null, false);
    expect(count(html, /data-hl="hard"/g)).toBe(3);
    expect(html).toContain(`<rect class="rsx__seg rsx__bar--hard" data-hl="hard" x="${RSX.SX[0]}" y="28" width="${RSX.SW}" height="56"></rect>`);
    expect(html).toContain(`<rect class="rsx__seg rsx__bar--hard" data-hl="hard" x="${RSX.SX[1]}" y="${kept[2].y}" width="${RSX.SW}" height="${kept[2].h}"></rect>`);
    expect(count(html, /rsx__seg--dead/g)).toBe(4);
    expect(html.indexOf('rsx__stack--prompts')).toBeLessThan(html.indexOf('rsx__stack--kept'));
    expect(html).toContain('>题目</text>');
    expect(html).toContain('>样本</text>');
  });

  it('four readout rows on the keep, cap, hard and budget keys, the legend and the axis note', () => {
    const html = render(8, null, false);
    const rows = [...html.matchAll(/<p class="rsx__row" data-hl="([a-z]+)">/g)].map((m) => m[1]);
    expect(rows).toEqual(['keep', 'cap', 'hard', 'budget']);
    expect(html).toContain('道（共 8 道）');
    expect(html).toContain('（占题目的 40%）');
    expect(count(html, /class="rsx__swatch rsx__swatch--dead rsx__bar--/g)).toBe(3);
    const legend = [...html.matchAll(/rsx__swatch--dead rsx__bar--([a-z]+)"[^>]*><\/rect><text class="rsx__name"[^>]*>([^<]+)</g)].map((m) => `${m[1]} ${m[2]}`);
    expect(legend).toEqual(['easy 易', 'mid 中', 'hard 难']);
    expect(html).toContain('横轴是 20 道题（通过率从高到低），柱高是这道题留下样本的概率');
    expect(html).toContain('aria-label="每道题采 8 个、留的条数不限、不补采：留下样本的题（期望）12.9 道，难题占保留样本的 6.3%"');
    expect(render(16, 2, true)).toContain('aria-label="每道题采 16 个、最多留 2 条、补采：留下样本的题（期望）18.5 道，难题占保留样本的 28.3%"');
  });

  it('the explorer starts at k = 8, no cap and no resampling, with the three slider labels', () => {
    const html = renderToStaticMarkup(<RejectionExplorer />);
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['采样数 k', '最多留几条', '补采 2k 个']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['8', '不限', '关']);
    expect(html).toContain('data-k="8" data-cap="不限" data-resample="0"');
    expect(html).toContain('一条都没留下的题再采 2k 个');
    expect(html).toContain('示意');
    expect(readouts(html)).toEqual(['12.9', '2.3', '42.9', '6.3%', '160.0']);
  });
});
