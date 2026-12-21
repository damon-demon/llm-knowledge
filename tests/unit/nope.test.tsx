import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import NopeExplorer, { NP_PARAMS, NopePlot } from '../../src/components/viz/NopeExplorer';
import {
  NP_ATTN_SCALE,
  NP_FLOOR,
  NP_GAP,
  NP_INTERVAL,
  NP_KEYS,
  NP_KS,
  NP_LAYERS,
  NP_M,
  NP_M_INIT,
  NP_TEMP_INIT,
  NP_TEMPS,
  NPX,
  npCurve,
  npIsNope,
  npLlama4Scale,
  npReadouts,
  npTarget,
  npUniform,
  npxBar,
  npxK,
  npxLayer,
  npxY,
} from '../../src/lib/nope';

const render = (t: number, m: number) => renderToStaticMarkup(<NopePlot temp={t} m={m} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const range = (a: number, b: number) => Array.from({ length: b - a + 1 }, (_, k) => a + k);
const lines = (html: string) => [...html.matchAll(/<polyline class="(nox__[^"]*)" points="([^"]*)"/g)].map((m) => [m[1], m[2]]);
const points = (c: number[]) => c.map((w, i) => `${npxK(NP_KS[i])},${npxY(w)}`).join(' ');
const NB = '\u00a0';
// 两档在 T = 2^10 到 2^24 时目标的权重（六位小数），和 solutions/position-encoding/test_nope_interleaved.py 一样
const PLAIN = [0.887904, 0.798327, 0.664292, 0.497302, 0.330926, 0.198264, 0.110039, 0.058223, 0.029984, 0.01522, 0.007668, 0.003849, 0.001928, 0.000965, 0.000483];
const LLAMA4 = [0.887904, 0.798327, 0.664292, 0.648634, 0.570711, 0.512826, 0.471821, 0.441864, 0.418292, 0.39823, 0.380103, 0.363103, 0.346833, 0.331107, 0.315844];

describe('the layers, the uniform output and the temperature', () => {
  it('the setting: 48 layers, every 4th without positions, 64 positions, a gap of 9, the 8192 and 0.1 of Llama 4, T = 2^10 to 2^24, the switch’s two states and keys', () => {
    expect([NP_LAYERS, NP_INTERVAL, NP_M, NP_GAP, NP_FLOOR, NP_ATTN_SCALE]).toEqual([48, 4, 64, 9, 8192, 0.1]);
    expect(NP_KS).toEqual(range(10, 24));
    expect(NP_TEMPS).toEqual(['不调', 'Llama 4']);
    expect(NP_KEYS).toEqual(['plain', 'llama4']);
    expect([NP_TEMP_INIT, NP_M_INIT]).toEqual([0, 8]);
  });

  it('layers 3, 7, …, 47 (from 0) take no positions: 12 of 48, the 4th of every group', () => {
    const nope = range(0, 47).filter(npIsNope);
    expect(nope).toEqual(range(0, 11).map((g) => 4 * g + 3));
    expect(nope.length).toBe(12);
    // 守卫的两侧：第 0 层和第 47 层能过，-1、48、1.5 报错
    for (const bad of [-1, 48, 1.5]) expect(() => npIsNope(bad)).toThrow(`layer ${bad} out of range 0 to 47`);
  });

  it('with equal scores and only <bos> carrying a 1, position m spreads its attention over m + 1 keys and outputs 1/(m + 1)', () => {
    expect([0, 1, 3, 8, 63].map(npUniform)).toEqual([1, 0.5, 0.25, 1 / 9, 1 / 64]);
    // 每一个位置都不同、往后越来越小，前馈层分得开
    for (let m = 1; m < 1000; m++) expect(npUniform(m)).toBeLessThan(npUniform(m - 1));
    for (const bad of [-1, 1.5]) expect(() => npUniform(bad)).toThrow(`the position must be a non-negative integer, got ${bad}`);
  });

  it('Llama 4 multiplies the query at position p by 1 + 0.1·ln(1 + ⌊(p + 1)/8192⌋): 1 below 8191, a step every 8192 positions', () => {
    expect([0, 8190].map(npLlama4Scale)).toEqual([1, 1]);
    expect(npLlama4Scale(8191)).toBe(1 + 0.1 * Math.log(2));
    expect(npLlama4Scale(16382)).toBe(npLlama4Scale(8191));
    expect(npLlama4Scale(16383)).toBe(1 + 0.1 * Math.log(3));
    expect(npLlama4Scale(2 ** 20 - 1)).toBe(1 + 0.1 * Math.log(129));
    expect(npLlama4Scale(10 * 2 ** 20 - 1)).toBe(1 + 0.1 * Math.log(1281));
    for (const bad of [-1, 2.5]) expect(() => npLlama4Scale(bad)).toThrow('positions must be non-negative integers');
  });

  it('a target with a gap g over T − 1 equal keys gets 1/(1 + (T − 1)e^(−sg)), which falls towards 0 as T grows', () => {
    expect(npTarget(1, 9, 1)).toBe(1);
    expect(npTarget(2, 0, 1)).toBe(0.5);
    // atol 1e-15：两种写法差在末位
    expect(Math.abs(npTarget(8192, 9, 1) - Math.exp(9) / (Math.exp(9) + 8191))).toBeLessThan(1e-15);
    expect(Math.abs(npTarget(100, 2, 1.5) - Math.exp(3) / (Math.exp(3) + 99))).toBeLessThan(1e-15);
    for (let k = 1; k < 30; k++) expect(npTarget(2 ** k, 9, 1)).toBeLessThan(npTarget(2 ** (k - 1), 9, 1));
    for (const bad of [0, 1.5]) expect(() => npTarget(bad, 9, 1)).toThrow('the number of keys must be positive integers');
    expect(() => npTarget(8, NaN, 1)).toThrow('the gap must be finite and the scale positive, got NaN and 1');
    expect(() => npTarget(8, 9, 0)).toThrow('the gap must be finite and the scale positive, got 9 and 0');
    // 有限的那一半：Infinity 的差和缩放也报错
    expect(() => npTarget(8, Infinity, 1)).toThrow('the gap must be finite and the scale positive, got Infinity and 1');
    expect(() => npTarget(8, 9, Infinity)).toThrow('the gap must be finite and the scale positive, got 9 and Infinity');
    // 和 Python 的守卫一样的另外三种坏值：-Infinity 的差、负的和 NaN 的缩放
    expect(() => npTarget(8, -Infinity, 1)).toThrow('the gap must be finite and the scale positive, got -Infinity and 1');
    expect(() => npTarget(8, 9, -1)).toThrow('the gap must be finite and the scale positive, got 9 and -1');
    expect(() => npTarget(8, 9.5, NaN)).toThrow('the gap must be finite and the scale positive, got 9.5 and NaN');
  });

  it('the two curves: the same up to T = 2^12, then the scaled one keeps the target far above the plain one', () => {
    const p = npCurve(0);
    const l = npCurve(1);
    // atol 5e-7：只核对到第六位小数
    p.forEach((w, i) => expect(Math.abs(w - PLAIN[i])).toBeLessThan(5e-7));
    l.forEach((w, i) => expect(Math.abs(w - LLAMA4[i])).toBeLessThan(5e-7));
    expect(l.slice(0, 3)).toEqual(p.slice(0, 3));
    for (let i = 3; i < 15; i++) expect(l[i] - p[i]).toBeGreaterThan(0.15);
    for (const bad of [2, -1, 0.5]) expect(() => npCurve(bad)).toThrow(`the temperature switch is 0 or 1, got ${bad}`);
  });
});

describe('the readouts', () => {
  it('at every position with either switch state', () => {
    for (const m of range(0, 63)) {
      expect(npReadouts(0, m)).toEqual({ name: '不调', key: 'plain', m, frac: `1/${m + 1}`, w13: '0.497', w20: '0.008', w24: '0.000', scale20: '1.000' });
      expect(npReadouts(1, m)).toEqual({ name: 'Llama 4', key: 'llama4', m, frac: `1/${m + 1}`, w13: '0.649', w20: '0.380', w24: '0.316', scale20: '1.486' });
    }
    for (const bad of [64, -1, 2.5]) expect(() => npReadouts(0, bad)).toThrow(`position ${bad} out of range`);
    expect(() => npReadouts(2, 0)).toThrow('the temperature switch is 0 or 1, got 2');
  });

  it('no readout near a rounding midpoint', () => {
    let worst = 1;
    for (const t of [0, 1]) {
      const c = npCurve(t);
      for (const x of [c[3], c[10], c[14], t ? npLlama4Scale(2 ** 20 - 1) : 1]) worst = Math.min(worst, Math.abs(((x * 1000) % 1) - 0.5));
    }
    // 最近的一个是 T = 2^24 时不调的 0.000483，离中点 0.017 个末位
    expect(worst).toBeGreaterThan(0.01);
  });
});

describe('NopePlot', () => {
  it('48 layer cells from x = 70, 6.5 apart, the 4th of every group in the NoPE class; ticks at layers 0, 3 and 47 (from 0)', () => {
    const html = render(0, 8);
    const cells = [...html.matchAll(/<rect class="(nox__layer[^"]*)" data-l="(\d+)" x="([\d.]+)" y="12" width="5.5" height="9"><\/rect>/g)];
    expect(cells.map((c) => Number(c[2]))).toEqual(range(0, 47));
    cells.forEach((c, l) => expect([c[1], Number(c[3])]).toEqual([npIsNope(l) ? 'nox__layer nox__layer--nope' : 'nox__layer', npxLayer(l)]));
    expect(html).toContain('<g class="nox__layers" data-hl="layers"><rect class="nox__hit" x="70" y="12" width="312" height="9"></rect>');
    expect(html).toContain('<text class="nox__rowname" x="4" y="20">48 层</text>');
    const ticks = [...html.matchAll(/class="nox__tick" x="([\d.]+)" y="(\d+)" text-anchor="middle">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])]);
    expect(ticks).toEqual([
      ['0', 72.75, 31],
      ['3', 92.25, 31],
      ['47', 378.25, 31],
      ['0', 45.1, 176],
      ['31', 113.3, 176],
      ['63', 183.7, 176],
      ...[['2¹⁰', 226], ['2¹³', 259], ['2¹⁶', 292], ['2²⁰', 336], ['2²⁴', 380]].map(([t, x]) => [t, x, 176]),
    ]);
  });

  it('64 bars of 1/(m + 1), the frame around position m, and the hit rect under them', () => {
    for (const m of [0, 8, 63]) {
      const html = render(0, m);
      const bars = [...html.matchAll(/<rect class="nox__bar" data-k="(\d+)" x="([\d.]+)" y="([\d.]+)" width="1.6" height="([\d.]+)"><\/rect>/g)];
      expect(bars.map((b) => Number(b[1]))).toEqual(range(0, 63));
      bars.forEach((b, i) => expect([Number(b[2]), Number(b[3]), Number(b[4])]).toEqual([npxBar(i), npxY(npUniform(i)), Number((162 - npxY(npUniform(i))).toFixed(2))]));
      const y = npxY(npUniform(m));
      expect(html).toContain(`<rect class="nox__cur" x="${Number((npxBar(m) - 0.7).toFixed(2))}" y="${Number((y - 0.7).toFixed(2))}" width="3" height="${Number((162 - y + 1.4).toFixed(2))}"></rect></g>`);
      expect(html).toContain(`data-temp="0" data-m="${m}"`);
    }
    expect(render(1, 0)).toContain('<rect class="nox__cur" x="43.6" y="51.3" width="3" height="111.4"></rect>');
    expect(render(1, 8)).toContain('<g class="nox__bars" data-hl="uniform"><rect class="nox__hit" x="44" y="52" width="140.8" height="110"></rect><rect class="nox__bar" data-k="0" x="44.3" y="52" width="1.6" height="110"></rect>');
  });

  it('the solid line is the switch’s state with a hit line under it, the dashed one never scaled; the 8192 line where Llama 4 starts', () => {
    for (const t of [0, 1]) {
      const html = render(t, 8);
      expect(lines(html)).toEqual([
        ['nox__hitline', points(npCurve(t))],
        ['nox__line nox__line--ref', points(npCurve(0))],
        ['nox__line', points(npCurve(t))],
      ]);
      expect(html).toContain(`<g class="nox__curves" data-hl="${NP_KEYS[t]}">`);
      expect(html).toContain('<line class="nox__floor" x1="259" y1="52" x2="259" y2="162"></line><text class="nox__flabel" x="261" y="61">8192</text>');
    }
    expect(points(npCurve(0)).startsWith('226,64.33 237,74.18 248,88.93 259,107.3 ')).toBe(true);
    expect(points(npCurve(1)).startsWith('226,64.33 237,74.18 248,88.93 259,90.65 ')).toBe(true);
    expect(points(npCurve(1)).endsWith(' 380,127.26')).toBe(true);
  });

  it('the grids, the y ticks, the names and the legend', () => {
    const html = render(0, 8);
    expect(count(html, /class="nox__grid"/g)).toBe(6);
    expect(html).toContain('<line class="nox__grid" x1="44" y1="162" x2="184.8" y2="162"></line><line class="nox__grid" x1="226" y1="162" x2="380" y2="162"></line>');
    const yt = [...html.matchAll(/class="nox__ytick" x="(\d+)" y="([\d.]+)" text-anchor="end">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])]);
    expect(yt).toEqual([
      ['0', 40, 165],
      ['0', 222, 165],
      ['0.5', 40, 110],
      ['0.5', 222, 110],
      ['1', 40, 55],
      ['1', 222, 55],
    ]);
    expect([...html.matchAll(/class="nox__rowname" x="([\d.]+)" y="(\d+)"[^>]*>([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])])).toEqual([
      ['48 层', 4, 20],
      ['这一层的输出', 44, 46],
      ['目标分到的权重', 226, 46],
      ['位置 m', 114.4, 192],
      ['上下文长度 T', 303, 192],
    ]);
    expect([...html.matchAll(/class="nox__name" x="(\d+)" y="208">([^<]*)</g)].map((m) => [m[2], Number(m[1])])).toEqual([
      ['不加位置编码', 16],
      ['RoPE', 96],
      ['开关的档', 242],
      ['不调', 316],
    ]);
    expect(html).toContain('<rect class="nox__swatch nox__layer nox__layer--nope" x="4" y="200" width="8" height="8"></rect>');
    expect(html).toContain('<line class="nox__swatch nox__line nox__line--ref" x1="300" y1="205" x2="312" y2="205"></line>');
    // 四个色块各在自己的名字左边：主色块、灰色块、实线、虚线
    expect([...html.matchAll(/<(?:rect|line) class="(nox__swatch[^"]*)" x1?="(\d+)"/g)].map((m) => [m[1], Number(m[2])])).toEqual([
      ['nox__swatch nox__layer nox__layer--nope', 4],
      ['nox__swatch nox__layer', 84],
      ['nox__swatch nox__line', 226],
      ['nox__swatch nox__line nox__line--ref', 300],
    ]);
  });

  it('the keys: layers on the strip and the third readout, uniform on the bars and the first, plain or llama4 on the curves and the second', () => {
    for (const t of [0, 1]) {
      const html = render(t, 8);
      expect(count(html, /data-hl="layers"/g)).toBe(2);
      expect(count(html, /data-hl="uniform"/g)).toBe(2);
      expect(count(html, new RegExp(`data-hl="${NP_KEYS[t]}"`, 'g'))).toBe(2);
      expect(count(html, new RegExp(`data-hl="${NP_KEYS[1 - t]}"`, 'g'))).toBe(0);
      expect(count(html, /class="nox__hit"/g)).toBe(2);
      expect(count(html, /class="nox__hitline"/g)).toBe(1);
    }
  });

  it('the readout rows carry their keys and the numbers', () => {
    const p = render(0, 8);
    expect(['frac', 'w13', 'w20', 'w24', 'scale'].map((k) => v(p, k))).toEqual(['1/9', '0.497', '0.008', '0.000', '1.000']);
    expect(p).toContain(`<p class="nox__row-read" data-hl="uniform">位置 8：均匀地分给 9${NB}个 key，输出 <b data-v="frac">1/9</b></p>`);
    expect(p).toContain(`<p class="nox__row-read" data-hl="plain">不调：目标的权重在 T${NB}=${NB}8192 时 <b data-v="w13">0.497</b>，T${NB}=${NB}2²⁰ 时 <b data-v="w20">0.008</b>，T${NB}=${NB}2²⁴ 时 <b data-v="w24">0.000</b>；T${NB}=${NB}2²⁰ 时 q 乘上 <b data-v="scale">1.000</b></p>`);
    expect(p).toContain(`<p class="nox__row-read" data-hl="layers">48${NB}层里每 4${NB}层的第 4${NB}层不加位置编码，共 12${NB}层</p>`);
    const l = render(1, 63);
    expect(['frac', 'w13', 'w20', 'w24', 'scale'].map((k) => v(l, k))).toEqual(['1/64', '0.649', '0.380', '0.316', '1.486']);
    expect(l).toContain(`<p class="nox__row-read" data-hl="llama4">Llama 4：目标的权重在 T${NB}=${NB}8192 时 `);
    expect(render(0, 0)).toContain('aria-label="位置 0 的输出 1/1；不调：T = 8192 时目标的权重 0.497，T = 2²⁰ 时 0.008"');
    expect(l).toContain('aria-label="位置 63 的输出 1/64；Llama 4：T = 8192 时目标的权重 0.649，T = 2²⁰ 时 0.380"');
    // 三行的次序：位置 m 的输出、目标的权重、层数
    for (const [h, k] of [[p, 'plain'], [l, 'llama4']]) expect([...h.matchAll(/<p class="nox__row-read" data-hl="([^"]*)"/g)].map((m) => m[1])).toEqual(['uniform', k, 'layers']);
  });

  it('the geometry: everything inside the board, the strip above the panels, the ticks, names and legend in rows that do not touch', () => {
    expect([npxLayer(0), npxLayer(47), npxBar(0), npxBar(63), npxK(10), npxK(24)]).toEqual([70, 375.5, 44.3, 182.9, 226, 380]);
    expect([npxY(0), npxY(0.5), npxY(1)]).toEqual([162, 107, 52]);
    expect(npxLayer(47) + NPX.SW).toBeLessThan(NPX.W - 4);
    expect(NPX.X0 + NP_M * NPX.BW + 16).toBeLessThan(npxK(10) - 4 - 13);
    // 层号是 9px 的数字，基线以下没有笔画；行名是 10px 的汉字，从基线往上约 10px：两行之间留 5px
    expect(NPX.Y0 - 6 - 10 - (NPX.SY + NPX.SH + 10)).toBeGreaterThanOrEqual(5);
    expect(NPX.TICK_Y - 7).toBeGreaterThan(npxY(0) + 3);
    expect(NPX.NAME_Y - NPX.TICK_Y).toBeGreaterThanOrEqual(13);
    expect(NPX.LEGEND_Y - NPX.NAME_Y).toBeGreaterThanOrEqual(13);
    expect(NPX.LEGEND_Y + 3).toBeLessThan(NPX.H);
    // 守卫的两侧
    for (const bad of [-1, 48, 0.5]) expect(() => npxLayer(bad)).toThrow(`layer ${bad} out of range 0 to 47`);
    for (const bad of [-1, 64]) expect(() => npxBar(bad)).toThrow(`position ${bad} out of range`);
    for (const bad of [9, 25, 12.5]) expect(() => npxK(bad)).toThrow(`k ${bad} out of range 10 to 24`);
    for (const bad of [-0.01, 1.01, NaN]) expect(() => npxY(bad)).toThrow(`a value in [0, 1], got ${bad}`);
  });

  it('the explorer starts at position 8 without the temperature, with the two slider labels and the note’s sentences', () => {
    const html = renderToStaticMarkup(<NopeExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="不加位置编码的层、因果 mask 下的均匀注意力和 Llama 4 的温度：拖动位置 m、切换温度，看 48 层里哪些层不加位置编码、位置 m 这一层的输出和目标的权重随上下文长度怎样变">');
    expect(html).toContain('<p class="nox__note">顶上是 Llama 4 Scout 的 48 层（transformers v5.27.1 的默认设置）：每 4 层的第 4 层不加位置编码、看全部的上文，其余的层用 RoPE、只看自己所在的 8192 个 token 一块。左边按 2305.19466 附录 C.1 的构造精确算出：内容分数都一样、只有位置 0 的 &lt;bos&gt; 的 value 是 1，因果 mask 下位置 m 均匀地看 m + 1 个 key，这一层的输出就是 1/(m + 1)，后面的前馈层能从它读出 m。右边是示意：T 个 key 里一个目标的 logit 比其余的高 9，其余的都一样；不调温度时 T 越大目标分到的越少，Llama 4 那一档在不加位置编码的层里给最后一个 query 乘上 1 + 0.1·ln(1 + ⌊T/8192⌋)，虚线是不调的那条。</p>');
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['位置 m', '温度']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['8', '不调']);
    expect(html).toContain('data-temp="0" data-m="8"');
    expect(html).toContain('左边按 2305.19466 附录 C.1 的构造精确算出');
    expect(html).toContain('右边是示意：T 个 key 里一个目标的 logit 比其余的高 9，其余的都一样；');
    expect(html).toContain('Llama 4 那一档在不加位置编码的层里给最后一个 query 乘上 1 + 0.1·ln(1 + ⌊T/8192⌋)，虚线是不调的那条。');
    expect(html).not.toContain('<!--');
  });

  it('NP_PARAMS: the position slider runs 0 to 63 and the switch has two states, with every step’s format', () => {
    expect(NP_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(NP_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([['m', '位置 m', 0, 63, 8], ['t', '温度', 0, 1, 0]]);
    expect(range(0, 63).map((i) => NP_PARAMS[0].format(i))).toEqual(range(0, 63).map(String));
    expect([0, 1].map((i) => NP_PARAMS[1].format(i))).toEqual(['不调', 'Llama 4']);
  });
});
