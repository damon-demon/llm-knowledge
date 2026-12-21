import { renderToStaticMarkup } from 'react-dom/server';
import type { ReactElement } from 'react';
import { describe, expect, it } from 'vitest';
import RopeBaseExplorer, { BasePlot, RB_PARAMS } from '../../src/components/viz/RopeBaseExplorer';
import { ropeWavelength } from '../../src/lib/rope';
import {
  BF16_BITS,
  FP16_BITS,
  FP32_BITS,
  RB_BASE_INIT,
  RB_BASE_NAMES,
  RB_BASES,
  RB_D,
  RB_L_INIT,
  RB_LS,
  RBX,
  RBX_BOTTOM,
  fpSpacing,
  floorLog2,
  rbIncomplete,
  rbNum,
  rbReadouts,
  rbxMid,
  rbxX,
  rbxY,
} from '../../src/lib/rope-base';

const render = (b: number, l: number) => renderToStaticMarkup(<BasePlot bIdx={b} lIdx={l} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const range = (a: number, b: number) => Array.from({ length: b - a + 1 }, (_, k) => a + k);
const bars = (html: string) => [...html.matchAll(/<rect class="(rbl__bar[^"]*)" data-i="(\d+)" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"/g)];
const NB = '\u00a0';
// 每个 base（行）、每个训练长度 L（列）下，在 L 内转不满一圈的对数
const COUNTS = [
  [4, 0, 0, 0, 0],
  [23, 18, 14, 4, 0],
  [35, 32, 29, 22, 15],
  [37, 33, 30, 24, 17],
  [41, 38, 35, 30, 24],
];

describe('the wavelengths and the pairs that never finish a turn within L', () => {
  it('the sliders: five bases, five training lengths, starting at b = 10⁴ and L = 4096', () => {
    expect(RB_D).toBe(128);
    expect(RB_BASES).toEqual([500, 1e4, 5e5, 1e6, 1e7]);
    expect(RB_BASE_NAMES).toEqual(['500', '10⁴', '5 × 10⁵', '10⁶', '10⁷']);
    expect(RB_LS).toEqual([2048, 4096, 8192, 32768, 131072]);
    expect([RB_BASE_INIT, RB_L_INIT]).toEqual([1, 1]);
    expect([BF16_BITS, FP16_BITS, FP32_BITS]).toEqual([8, 11, 24]);
  });

  it('λᵢ = 2π/θᵢ: 2π on pair 0, ten times longer every 16 pairs at b = 10⁴, so pairs 46 to 63 pass L = 4096', () => {
    expect(ropeWavelength(0, 128, 1e4)).toBe(2 * Math.PI);
    expect(ropeWavelength(16, 128, 1e4) / ropeWavelength(0, 128, 1e4)).toBeCloseTo(10, 10);
    expect(ropeWavelength(45, 128, 1e4)).toBeLessThan(4096);
    expect(ropeWavelength(46, 128, 1e4)).toBeGreaterThan(4096);
    expect(rbIncomplete(128, 1e4, 4096)).toEqual(range(46, 63));
    // 波长写成 1/θᵢ 的话，超过 4096 的只有第 58 到 63 对
    expect(range(0, 63).filter((i) => 1 / 1e4 ** ((-2 * i) / 128) > 4096)).toEqual(range(58, 63));
  });

  it('at every base and L the never-finishing pairs are the top ones, as many as the table says', () => {
    RB_BASES.forEach((b, bi) =>
      RB_LS.forEach((L, li) => {
        const inc = rbIncomplete(128, b, L);
        expect(inc.length).toBe(COUNTS[bi][li]);
        expect(inc).toEqual(inc.length ? range(64 - inc.length, 63) : []);
      }),
    );
    // d 换一次：64 维（32 对）时 b = 10⁴、L = 4096 有 9 对
    expect(rbIncomplete(64, 1e4, 4096)).toEqual(range(23, 31));
  });

  it('a pair whose wavelength equals L finishes exactly one turn and is not counted; base, L and d are checked', () => {
    expect(rbIncomplete(2, 10, 2 * Math.PI)).toEqual([]);
    expect(rbIncomplete(2, 10, 6.28)).toEqual([0]);
    expect(rbIncomplete(4, 100, 63)).toEqual([]);
    expect(rbIncomplete(4, 100, 62.8)).toEqual([1]);
    // 守卫的两侧：比 1 大一点的 base、不到 1 的正数 L 能过，base = 1、L = 0 和 NaN 报错
    expect(rbIncomplete(2, 1.5, 1)).toEqual([0]);
    expect(rbIncomplete(2, 1e4, 0.5)).toEqual([0]);
    expect(() => rbIncomplete(128, 1, 4096)).toThrow('the base b must be greater than 1, got 1');
    expect(() => rbIncomplete(128, 1e4, 0)).toThrow('the training length L must be positive, got 0');
    expect(() => rbIncomplete(128, 1e4, NaN)).toThrow('the training length L must be positive, got NaN');
    expect(() => rbIncomplete(3, 1e4, 4096)).toThrow('ropeTheta: d must be a positive even integer, got 3');
    expect(() => rbIncomplete(0, 1e4, 4096)).toThrow('ropeTheta: d must be a positive even integer, got 0');
  });
});

describe('the spacing of floating-point numbers', () => {
  it('⌊log₂ x⌋ is exact on both sides of every power of two', () => {
    for (let k = -30; k <= 60; k++) {
      expect(floorLog2(2 ** k)).toBe(k);
      expect(floorLog2(2 ** k * (1 - 2 ** -53))).toBe(k - 1);
      expect(floorLog2(2 ** k * 1.5)).toBe(k);
    }
    expect([floorLog2(4095), floorLog2(4096), floorLog2(0.75)]).toEqual([11, 12, -1]);
    expect(() => floorLog2(0)).toThrow('a positive finite number, got 0');
    expect(() => floorLog2(Infinity)).toThrow('a positive finite number, got Infinity');
  });

  it('BF16 keeps 8 significant bits, so the gap is 16 between 2048 and 4096; FP16 keeps 11 and FP32 24', () => {
    expect([fpSpacing(2047, 8), fpSpacing(2048, 8), fpSpacing(4095, 8), fpSpacing(4096, 8)]).toEqual([8, 16, 16, 32]);
    expect([fpSpacing(255, 8), fpSpacing(256, 8), fpSpacing(511, 8)]).toEqual([1, 2, 2]);
    expect(fpSpacing(4095, FP16_BITS)).toBe(2);
    expect(fpSpacing(4095, FP32_BITS)).toBe(2 ** -12);
    expect(fpSpacing(2 ** 24, FP32_BITS)).toBe(2);
    expect(fpSpacing(2 ** 24 - 1, FP32_BITS)).toBe(1);
    // FP32 的间隔和 Math.fround 对得上：x + 间隔能精确表示，x + 间隔/2 不能
    for (const x of [1, 3, 2047, 4095, 4096, 8191, 32767, 131071, 2 ** 24 - 1, 0.1]) {
      const fx = Math.fround(x);
      const s = fpSpacing(fx, FP32_BITS);
      expect(Math.fround(fx + s)).toBe(fx + s);
      expect(Math.fround(fx + s / 2)).not.toBe(fx + s / 2);
    }
    // 守卫的两侧，和 Python 的 spacing 报一样的话：1 位有效位能过（3 在 [2, 4) 里，间隔是 2），0 位、7.5 位报错
    expect(fpSpacing(3, 1)).toBe(2);
    expect(() => fpSpacing(4095, 0)).toThrow('the number of significant bits must be a positive integer, got 0');
    expect(() => fpSpacing(4095, 7.5)).toThrow('the number of significant bits must be a positive integer, got 7.5');
  });
});

describe('the readouts', () => {
  it('at every base and L', () => {
    const all = RB_BASES.map((_, b) => RB_LS.map((_, l) => rbReadouts(b, l)));
    expect(all.flat().map((r) => r.lo)).toEqual(Array(25).fill('6.28'));
    expect(all.map((row) => row[0].hi)).toEqual([`2.85${NB}×${NB}10³`, `5.44${NB}×${NB}10⁴`, `2.56${NB}×${NB}10⁶`, `5.06${NB}×${NB}10⁶`, `4.88${NB}×${NB}10⁷`]);
    expect(all.map((row) => row.map((r) => r.incomplete))).toEqual(COUNTS);
    expect(all.map((row) => row.map((r) => r.first))).toEqual(COUNTS.map((row) => row.map((n) => (n ? 64 - n : null))));
    expect(all[1].map((r) => [r.L, r.m, r.bf16, r.fp32])).toEqual([
      [2048, 2047, '8', '1/8192'],
      [4096, 4095, '16', '1/4096'],
      [8192, 8191, '32', '1/2048'],
      [32768, 32767, '128', '1/512'],
      [131072, 131071, '512', '1/128'],
    ]);
    // 间隔只看 L，不看 base
    for (const row of all) expect(row.map((r) => r.bf16)).toEqual(['8', '16', '32', '128', '512']);
    expect(all.map((row) => row[0].base)).toEqual(RB_BASE_NAMES);
    expect(() => rbReadouts(5, 0)).toThrow('base index 5 out of range');
    expect(() => rbReadouts(0, -1)).toThrow('length index -1 out of range');
    // 和 Python 的 figure_readouts 一样只收整数档位
    expect(() => rbReadouts(1.5, 0)).toThrow('base index 1.5 out of range');
    expect(() => rbReadouts(0, 1.5)).toThrow('length index 1.5 out of range');
  });

  it('three significant digits, a × 10ⁿ from 1000 up, and no wavelength near a rounding midpoint', () => {
    expect([rbNum(6.2832), rbNum(999.4), rbNum(1000), rbNum(54410)]).toEqual(['6.28', '999', `1.00${NB}×${NB}10³`, `5.44${NB}×${NB}10⁴`]);
    // 守卫和 Python 的 num 报一样的话：0 和无穷大报错（无穷大 TS 写 Infinity，Python 写 inf）
    expect(() => rbNum(0)).toThrow('a positive finite number, got 0');
    expect(() => rbNum(Infinity)).toThrow('a positive finite number, got Infinity');
    let worst = 1;
    for (const b of RB_BASES) {
      for (const i of [0, 63]) {
        const x = ropeWavelength(i, 128, b);
        const f = Math.abs(((x / 10 ** (Math.floor(Math.log10(x)) - 2)) % 1) - 0.5);
        worst = Math.min(worst, f);
      }
    }
    // 最近的一个离中点 0.067 个末位（b = 10⁷ 时的 λ₆₃ = 4.8843 × 10⁷）
    expect(worst).toBeGreaterThan(0.06);
  });
});

describe('BasePlot', () => {
  it('64 bars rising from λ = 1 to their wavelength, the ones past L in the warning colour, with the ladder key', () => {
    const html = render(1, 1);
    const bs = bars(html);
    expect(bs.map((m) => Number(m[2]))).toEqual(range(0, 63));
    expect(bs.map((m) => [Number(m[3]), Number(m[4]), Number(m[5])])).toEqual(range(0, 63).map((i) => [rbxX(i), rbxY(ropeWavelength(i, 128, 1e4)), RBX.BAR]));
    for (const m of bs) expect(Number(m[4]) + Number(m[6])).toBeCloseTo(RBX_BOTTOM, 6);
    expect(Number(bs[0][6])).toBe(11.97);
    expect(bs.filter((m) => m[1] === 'rbl__bar rbl__bar--inc').map((m) => Number(m[2]))).toEqual(range(46, 63));
    expect(bs.filter((m) => m[1] === 'rbl__bar').length).toBe(46);
    expect(count(html, /data-hl="ladder"/g)).toBe(2);
    expect(count(html, /data-hl="incomplete"/g)).toBe(2);
    expect(count(html, /data-hl="bf16"/g)).toBe(1);
    expect(count(html, /class="rbl__hit"/g)).toBe(1);
    expect(html).toContain('data-base="10000" data-l="4096"');
    // b = 500 时 L = 4096 以上每一对都转得满一圈；b = 10⁷、L = 2048 时 41 对转不满
    expect(bars(render(0, 1)).filter((m) => m[1] !== 'rbl__bar').length).toBe(0);
    expect(bars(render(4, 0)).filter((m) => m[1] === 'rbl__bar rbl__bar--inc').map((m) => Number(m[2]))).toEqual(range(23, 63));
  });

  it('the note’s sentence holds at every base and L: the warning bars are exactly the ones whose top is above the dashed line', () => {
    for (const [b, base] of RB_BASES.entries())
      for (const [l, L] of RB_LS.entries()) {
        const bs = bars(render(b, l));
        const yL = rbxY(L);
        const above = bs.filter((m) => Number(m[4]) < yL).map((m) => Number(m[2]));
        expect(bs.filter((m) => m[1] === 'rbl__bar rbl__bar--inc').map((m) => Number(m[2])), `${base} ${L}`).toEqual(above);
        expect(above, `${base} ${L}`).toEqual(rbIncomplete(RB_D, base, L));
        // 高低只用来对颜色：b = 10⁴、L = 4096 时第 45 对的 λ ≈ 4080，柱顶在虚线下 0.03 像素，看不出高低，靠颜色分
      }
  });

  it('the dashed line at L with its name, the decade grid, the ticks and the legend', () => {
    const html = render(1, 1);
    const yL = rbxY(4096);
    expect(yL).toBe(77.81);
    expect(html).toContain(`<g class="rbl__limit" data-hl="incomplete"><line class="rbl__hitline" x1="46" y1="${yL}" x2="378.8" y2="${yL}"></line><line class="rbl__len" x1="46" y1="${yL}" x2="378.8" y2="${yL}"></line><text class="rbl__llabel" x="48" y="74.81">L = 4096</text></g>`);
    expect(render(1, 4)).toContain(`<text class="rbl__llabel" x="48" y="${Number((rbxY(131072) - 3).toFixed(2))}">L = 131072</text>`);
    expect(count(html, /class="rbl__grid"/g)).toBe(9);
    const yt = [...html.matchAll(/class="rbl__ytick" x="42" y="([\d.]+)" text-anchor="end">([^<]*)</g)].map((m) => [m[2], Number(m[1])]);
    expect(yt).toEqual([
      ['1', 135.5],
      ['10²', 105.5],
      ['10⁴', 75.5],
      ['10⁶', 45.5],
      ['10⁸', 15.5],
    ]);
    const ticks = [...html.matchAll(/class="rbl__tick" x="([\d.]+)" y="(\d+)" text-anchor="middle">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])]);
    expect(ticks).toEqual([0, 16, 32, 48, 63].map((i) => [String(i), rbxMid(i), 147]));
    expect(html).toContain('<text class="rbl__rowname" x="4" y="30.5">λᵢ</text>');
    expect(html).toContain('<text class="rbl__rowname" x="36" y="147" text-anchor="end">第 i 对</text>');
    // 图例：主色的色块挨着「转得满一圈」，警示色的挨着「转不满一圈」
    expect(html).toContain('<rect class="rbl__swatch rbl__bar" x="4" y="156" width="10" height="8"></rect><text class="rbl__name" x="18" y="164">在 L 内转得满一圈</text>');
    expect(html).toContain('<rect class="rbl__swatch rbl__bar--inc" x="150" y="156" width="10" height="8"></rect><text class="rbl__name" x="164" y="164">λᵢ &gt; L，在 L 内转不满一圈</text>');
  });

  it('the readout rows carry their keys and the numbers', () => {
    const html = render(1, 1);
    expect(['lo', 'hi', 'L', 'inc', 'range', 'm', 'bf16', 'fp32'].map((k) => v(html, k))).toEqual(['6.28', `5.44${NB}×${NB}10⁴`, '4096', `18${NB}对`, '第 46 到 63 对', '4095', '16', '1/4096']);
    expect(html).toContain(`<p class="rbl__row-read" data-hl="ladder">波长 λᵢ = 2π/θᵢ 从第 0 对的 <b data-v="lo">6.28</b> 到第 63 对的 <b data-v="hi">5.44${NB}×${NB}10⁴</b></p>`);
    expect(html).toContain(`<p class="rbl__row-read" data-hl="incomplete">在训练长度 L = <b data-v="L">4096</b> 内转不满一圈的 <b data-v="inc">18${NB}对</b>（<b data-v="range">第 46 到 63 对</b>）</p>`);
    expect(html).toContain('<p class="rbl__row-read" data-hl="bf16">位置 L − 1 = <b data-v="m">4095</b> 附近相邻两个可表示的数，BF16 差 <b data-v="bf16">16</b>，FP32 差 <b data-v="fp32">1/4096</b></p>');
    const none = render(0, 4);
    expect(['lo', 'hi', 'L', 'inc', 'range', 'm', 'bf16', 'fp32'].map((k) => v(none, k))).toEqual(['6.28', `2.85${NB}×${NB}10³`, '131072', `0${NB}对`, undefined, '131071', '512', '1/128']);
    expect(none).toContain(`内转不满一圈的 <b data-v="inc">0${NB}对</b></p>`);
    const big = render(4, 3);
    expect(['hi', 'inc', 'range', 'bf16', 'fp32'].map((k) => v(big, k))).toEqual([`4.88${NB}×${NB}10⁷`, `30${NB}对`, '第 34 到 63 对', '128', '1/512']);
  });

  it('the geometry: 64 slots from x = 46, λ from 1 at y = 132 up to 10⁸ at y = 12, the label clear of the bars, everything inside the board', () => {
    expect([rbxX(0), rbxX(1), rbxX(63)]).toEqual([46.9, 52.1, 374.5]);
    expect([rbxMid(0), rbxMid(63)]).toEqual([48.6, 376.2]);
    expect(rbxX(63) + RBX.BAR).toBeLessThan(RBX.W);
    expect(RBX_BOTTOM).toBe(132);
    expect([rbxY(1), rbxY(10), rbxY(1e8)]).toEqual([132, 117, 12]);
    // 最长的波长（b = 10⁷ 的第 63 对）也在纵轴里
    expect(ropeWavelength(63, 128, 1e7)).toBeLessThan(1e8);
    // 「L = 131072」（9px 的等宽字约 54 宽，从 x = 48 起）下面的前 12 对，在每个 base 下都比虚线矮
    for (const b of RB_BASES) for (const L of RB_LS) for (let i = 0; i < 12; i++) expect(rbxY(ropeWavelength(i, 128, b))).toBeGreaterThan(rbxY(L) + 1);
    expect(rbxX(11)).toBeGreaterThan(48 + 54);
    // 第 i 对那一行在纵轴最下面的「1」（基线 135.5）下面，图例隔开一行字
    expect(RBX.I_Y - 10).toBeGreaterThan(RBX_BOTTOM + 3.5);
    expect(RBX.LEGEND_Y - RBX.I_Y).toBeGreaterThanOrEqual(13);
    expect(RBX.LEGEND_Y + 3).toBeLessThan(RBX.H);
    expect(RBX.NAME_X).toBeLessThan(rbxMid(0) - 9);
    // 守卫的两侧：第 0 到 63 对能过（上面），-1、64、1.5 报错
    for (const bad of [-1, 64, 1.5]) expect(() => rbxX(bad)).toThrow(`pair ${bad} out of range`);
    expect(() => rbxY(0.5)).toThrow('a wavelength in [1, 1e8], got 0.5');
    expect(() => rbxY(2e8)).toThrow('a wavelength in [1, 1e8], got 200000000');
  });

  it('the explorer starts at b = 10⁴ and L = 4096, with the two slider labels', () => {
    const html = renderToStaticMarkup(<RopeBaseExplorer />);
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['base b', '训练长度 L']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['10⁴', '4096']);
    expect(html).toContain('data-base="10000" data-l="4096"');
    expect(['lo', 'hi', 'inc', 'bf16', 'fp32'].map((k) => v(html, k))).toEqual(['6.28', `5.44${NB}×${NB}10⁴`, `18${NB}对`, '16', '1/4096']);
    expect(html).toContain('FP32 能精确表示 2²⁴ = 16,777,216 以内的每个整数。');
    expect(html).toContain('数都按这个设定精确算出，不是测出来的效果。');
    expect(html).not.toContain('<!--');
  });
  it('RB_PARAMS: the base slider runs 500 to 10⁷ and the length slider 2048 to 131072, with every step’s format', () => {
    expect(RB_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(RB_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([['b', 'base b', 0, 4, 1], ['l', '训练长度 L', 0, 4, 1]]);
    expect([0, 1, 2, 3, 4].map((i) => RB_PARAMS[0].format(i))).toEqual(['500', '10⁴', '5 × 10⁵', '10⁶', '10⁷']);
    expect([0, 1, 2, 3, 4].map((i) => RB_PARAMS[1].format(i))).toEqual(['2048', '4096', '8192', '32768', '131072']);
    // 两个档位的守卫：两端能过，出了两端报错
    expect(rbReadouts(0, 0).L).toBe(2048);
    expect(rbReadouts(4, 4).L).toBe(131072);
    expect(() => rbReadouts(-1, 0)).toThrow('base index -1 out of range');
    expect(() => rbReadouts(0, 5)).toThrow('length index 5 out of range');
  });
});

// D231：评审 13a Task 1 的重要问题 2 在 Task 3 上的同类缺口——aria-label、整段说明、类名、命中矩形和命中线、网格、整行读数、每个函数的每个参数
const ariaOf = (html: string) => /<svg class="viz-svg"[^>]* aria-label="([^"]*)"/.exec(html)?.[1];
const unesc = (s: string | undefined) => s?.replaceAll('&gt;', '>').replaceAll('&lt;', '<');
const NOTE =
  '设定：每个注意力头 d = 128 维、64 对。柱子是第 i 对的波长 λᵢ = 2π/θᵢ（θᵢ = b 的 −2i/d 次方），纵轴是对数坐标，往上每一格乘上 10；虚线是训练长度 L。警示色的柱子比虚线高，λᵢ > L，这些对在训练长度内转不满一圈，训练时只见过一段弧。最下面一行是位置 L − 1 本身用 BF16（8 位有效二进制位）和 FP32（24 位）存时，它附近相邻两个可表示的数差多少；FP32 能精确表示 2²⁴ = 16,777,216 以内的每个整数。数都按这个设定精确算出，不是测出来的效果。';

describe('D231: what the markup says, whole', () => {
  it('the board’s aria-label, whole, with pairs that never finish a turn and with none (lo and hi, L and L − 1, BF16 and FP32 each in their own place)', () => {
    expect(ariaOf(render(1, 1))).toBe(`base b = 10⁴、L = 4096：波长从第 0 对的 6.28 到第 63 对的 5.44${NB}×${NB}10⁴；在 L 内转不满一圈的 18 对；位置 4095 附近 BF16 相邻两个数差 16，FP32 差 1/4096`);
    expect(ariaOf(render(0, 4))).toBe(`base b = 500、L = 131072：波长从第 0 对的 6.28 到第 63 对的 2.85${NB}×${NB}10³；在 L 内转不满一圈的 0 对；位置 131071 附近 BF16 相邻两个数差 512，FP32 差 1/128`);
    expect(ariaOf(render(2, 3))).toBe(`base b = 5 × 10⁵、L = 32768：波长从第 0 对的 6.28 到第 63 对的 2.56${NB}×${NB}10⁶；在 L 内转不满一圈的 22 对；位置 32767 附近 BF16 相邻两个数差 128，FP32 差 1/512`);
    expect(ariaOf(render(4, 0))).toBe(`base b = 10⁷、L = 2048：波长从第 0 对的 6.28 到第 63 对的 4.88${NB}×${NB}10⁷；在 L 内转不满一圈的 41 对；位置 2047 附近 BF16 相邻两个数差 8，FP32 差 1/8192`);
  });

  it('the explorer’s own label, and the note whole (every clause)', () => {
    const html = renderToStaticMarkup(<RopeBaseExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="RoPE 的波长和训练长度：拖动 base b 和训练长度 L，看 64 对维度的波长、在 L 内转不满一圈的对和位置的精度">');
    // React 把 > 写成 &gt;
    expect(unesc(/<p class="rbl__note">([^<]*)<\/p>/.exec(html)?.[1])).toBe(NOTE);
    expect(html).toContain('<div class="rbl" data-base="10000" data-l="4096">');
  });

  it('the classes the CSS and the E2E use occur the right number of times, and the keys sit on the right elements', () => {
    const html = renderToStaticMarkup(<RopeBaseExplorer />);
    const once = ['rbl', 'rbl__bars', 'rbl__hit', 'rbl__limit', 'rbl__hitline', 'rbl__len', 'rbl__llabel', 'rbl__key', 'rbl__read', 'rbl__note'];
    for (const c of once) expect([c, count(html, new RegExp(`class="${c}"`, 'g'))]).toEqual([c, 1]);
    expect(count(html, /class="rbl__grid"/g)).toBe(9);
    expect(count(html, /class="rbl__ytick"/g)).toBe(5);
    expect(count(html, /class="rbl__tick"/g)).toBe(5);
    expect(count(html, /class="rbl__rowname"/g)).toBe(2);
    expect(count(html, /class="rbl__swatch rbl__bar/g)).toBe(2);
    expect(count(html, /class="rbl__name"/g)).toBe(2);
    expect(count(html, /class="rbl__row-read"/g)).toBe(3);
    expect(count(html, /class="rbl__bar( rbl__bar--inc)?" data-i=/g)).toBe(64);
    expect(html).toContain('<g class="rbl__bars" data-hl="ladder">');
    expect(html).toContain('<g class="rbl__limit" data-hl="incomplete">');
    expect(html).toContain('<p class="rbl__row-read" data-hl="ladder">');
    expect(html).toContain('<p class="rbl__row-read" data-hl="incomplete">');
    expect(html).toContain('<p class="rbl__row-read" data-hl="bf16">');
    expect(html).toContain('<div class="rbl__read">');
    // 命中矩形在柱子那一组的第一个孩子（先画，在柱子下面），命中线在虚线那一组的第一个孩子
    expect(html).toContain('<g class="rbl__bars" data-hl="ladder"><rect class="rbl__hit"');
    expect(html).toContain('<g class="rbl__limit" data-hl="incomplete"><line class="rbl__hitline"');
    expect(html.indexOf('class="rbl__hit"')).toBeLessThan(html.indexOf('data-i="0"'));
    // 图例的两个色块和两个名字都在 rbl__key 这一组里
    expect(/<g class="rbl__key">(.*?)<\/g>/.exec(html)?.[1].match(/<(rect|text) /g)).toEqual(['<rect ', '<text ', '<rect ', '<text ']);
  });

  it('the board is 400 × 172, the hit rectangle covers the 64 slots and the 8 decades exactly, and the 9 grid lines span the same width at every decade', () => {
    const html = render(1, 1);
    expect(html).toContain('viewBox="0 0 400 172"');
    expect([RBX.W, RBX.H]).toEqual([400, 172]);
    const hit = /<rect class="rbl__hit" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"><\/rect>/.exec(html)!;
    expect(hit.slice(1).map(Number)).toEqual([RBX.X0, RBX.TOP_Y, 64 * RBX.SLOT, 8 * RBX.DEC]);
    expect(hit.slice(1).map(Number)).toEqual([46, 12, 332.8, 120]);
    const grid = [...html.matchAll(/<line class="rbl__grid" x1="([\d.]+)" y1="([\d.]+)" x2="([\d.]+)" y2="([\d.]+)"><\/line>/g)].map((m) => m.slice(1).map(Number));
    expect(grid).toEqual(range(0, 8).map((k) => [46, 132 - 15 * k, 378.8, 132 - 15 * k]));
    // 命中矩形盖住每根柱子的整个范围
    expect(RBX.X0 + 64 * RBX.SLOT).toBeGreaterThan(rbxX(63) + RBX.BAR);
    expect(RBX.TOP_Y).toBeLessThanOrEqual(Math.min(...bars(html).map((m) => Number(m[4]))));
  });

  it('the dashed line and its hit line run the whole width at the y of L, for every L, with the name above the line', () => {
    const at = (yL: string, ly: string, name: string) => `<g class="rbl__limit" data-hl="incomplete"><line class="rbl__hitline" x1="46" y1="${yL}" x2="378.8" y2="${yL}"></line><line class="rbl__len" x1="46" y1="${yL}" x2="378.8" y2="${yL}"></line><text class="rbl__llabel" x="48" y="${ly}">L = ${name}</text></g>`;
    const want: [number, string, string, string][] = [[0, '82.33', '79.33', '2048'], [1, '77.81', '74.81', '4096'], [2, '73.3', '70.3', '8192'], [3, '64.27', '61.27', '32768'], [4, '55.24', '52.24', '131072']];
    for (const [l, yL, ly, name] of want) {
      expect(rbxY(RB_LS[l])).toBe(Number(yL));
      expect(render(1, l)).toContain(at(yL, ly, name));
    }
  });

  it('the readout rows, whole, at settings where their numbers differ from the neighbours’: some pairs (b = 5 × 10⁵, L = 32768), none (b = 500, L = 131072), most (b = 10⁷, L = 2048)', () => {
    const row = (html: string, key: string) => unesc(new RegExp(`<p class="rbl__row-read" data-hl="${key}">(.*?)</p>`).exec(html)?.[1]);
    const mid = render(2, 3);
    expect(row(mid, 'ladder')).toBe(`波长 λᵢ = 2π/θᵢ 从第 0 对的 <b data-v="lo">6.28</b> 到第 63 对的 <b data-v="hi">2.56${NB}×${NB}10⁶</b>`);
    expect(row(mid, 'incomplete')).toBe(`在训练长度 L = <b data-v="L">32768</b> 内转不满一圈的 <b data-v="inc">22${NB}对</b>（<b data-v="range">第 42 到 63 对</b>）`);
    expect(row(mid, 'bf16')).toBe('位置 L − 1 = <b data-v="m">32767</b> 附近相邻两个可表示的数，BF16 差 <b data-v="bf16">128</b>，FP32 差 <b data-v="fp32">1/512</b>');
    const none = render(0, 4);
    expect(row(none, 'ladder')).toBe(`波长 λᵢ = 2π/θᵢ 从第 0 对的 <b data-v="lo">6.28</b> 到第 63 对的 <b data-v="hi">2.85${NB}×${NB}10³</b>`);
    expect(row(none, 'incomplete')).toBe(`在训练长度 L = <b data-v="L">131072</b> 内转不满一圈的 <b data-v="inc">0${NB}对</b>`);
    expect(row(none, 'bf16')).toBe('位置 L − 1 = <b data-v="m">131071</b> 附近相邻两个可表示的数，BF16 差 <b data-v="bf16">512</b>，FP32 差 <b data-v="fp32">1/128</b>');
    const most = render(4, 0);
    expect(row(most, 'incomplete')).toBe(`在训练长度 L = <b data-v="L">2048</b> 内转不满一圈的 <b data-v="inc">41${NB}对</b>（<b data-v="range">第 23 到 63 对</b>）`);
    expect(row(most, 'bf16')).toBe('位置 L − 1 = <b data-v="m">2047</b> 附近相邻两个可表示的数，BF16 差 <b data-v="bf16">8</b>，FP32 差 <b data-v="fp32">1/8192</b>');
  });

  it('every parameter of every exported function is varied: rbxX, rbxMid, rbxY, rbNum, rbIncomplete (d, base and L together), floorLog2 and fpSpacing', () => {
    expect([rbxX(1), rbxX(31), rbxX(62)]).toEqual([52.1, 208.1, 369.3]);
    expect([rbxMid(1), rbxMid(31), rbxMid(62)]).toEqual([53.8, 209.8, 371.0]);
    expect([rbxY(100), rbxY(2048), rbxY(4096), rbxY(8192), rbxY(32768), rbxY(131072)]).toEqual([102, 82.33, 77.81, 73.3, 64.27, 55.24]);
    expect([rbNum(0.005), rbNum(0.5), rbNum(1e7), rbNum(123456)]).toEqual(['0.00500', '0.500', `1.00${NB}×${NB}10⁷`, `1.23${NB}×${NB}10⁵`]);
    // d、base、L 一起换：32 对（d = 64）、base = 500 时 L = 2048 下只有最后两对转不满，L = 20 下第 6 到 31 对；base = 10⁷ 时 L = 2048 下第 12 到 31 对；4 对（d = 8）时 L = 100 下最后两对，L = 2 下全部
    expect(rbIncomplete(64, 500, 2048)).toEqual([30, 31]);
    expect(rbIncomplete(64, 500, 20)).toEqual(range(6, 31));
    expect(rbIncomplete(64, 1e7, 2048)).toEqual(range(12, 31));
    expect(rbIncomplete(8, 1e4, 100)).toEqual([2, 3]);
    expect(rbIncomplete(8, 1e4, 2)).toEqual([0, 1, 2, 3]);
    // 在 [2^k, 2^(k+1)) 里的数，包括刚过 2 的幂的数
    for (let k = -10; k <= 40; k++) expect(floorLog2(2 ** k * (1 + 2 ** -52))).toBe(k);
    expect([fpSpacing(1, 24), fpSpacing(0.75, 8), fpSpacing(1e6, 11), fpSpacing(1e6, 2)]).toEqual([2 ** -23, 2 ** -8, 2 ** 9, 2 ** 18]);
  });
});

describe('D234: each slider drives its own axis, and the groups keep their order', () => {
  it('the explorer hands the base slider to bIdx and the length slider to lIdx (both start at 1, so the initial render cannot tell them apart)', () => {
    const kids = (RopeBaseExplorer() as unknown as { props: { children: (v: Record<string, number>) => ReactElement } }).props.children;
    for (const [b, l] of [[0, 4], [4, 0], [2, 3]]) {
      const html = renderToStaticMarkup(kids({ b, l }));
      expect(html).toContain(`data-base="${RB_BASES[b]}" data-l="${RB_LS[l]}"`);
    }
  });
  it('the bars and their hit rectangle come before the dashed line, so the line and its hit line lie on top and take the pointer; the readout rows go ladder, incomplete, bf16', () => {
    const html = render(1, 1);
    const at = (s: string) => html.indexOf(s);
    expect(at('<g class="rbl__bars"')).toBeGreaterThan(-1);
    expect(at('<g class="rbl__bars"')).toBeLessThan(at('<g class="rbl__limit"'));
    expect(at('<g class="rbl__limit"')).toBeLessThan(at('<g class="rbl__key"'));
    expect([...html.matchAll(/<p class="rbl__row-read" data-hl="(\w+)"/g)].map((m) => m[1])).toEqual(['ladder', 'incomplete', 'bf16']);
  });
});
