import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import RelBiasExplorer, { BiasPlot, PB_PARAMS } from '../../src/components/viz/RelBiasExplorer';
import {
  PB_BUCKETS,
  PB_H,
  PB_HEAD_INIT,
  PB_KEYS,
  PB_MAX_DIST,
  PB_METHOD_INIT,
  PB_METHODS,
  PB_T,
  PBX,
  pbBias,
  pbReadouts,
  pbSlope,
  pbWeights,
  pbxBar,
  pbxCol,
  pbxFill,
  pbxH,
  pbxMid,
  pbxRow,
  t5Bucket,
  t5FirstDistance,
} from '../../src/lib/rel-bias';

const render = (method: number, h: number) => renderToStaticMarkup(<BiasPlot method={method} h={h} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const range = (a: number, b: number) => Array.from({ length: b - a + 1 }, (_, k) => a + k);
const cells = (html: string) => [...html.matchAll(/<rect class="pbx__cell" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)" fill-opacity="([\d.]+)"/g)];
const bars = (html: string) => [...html.matchAll(/<rect class="pbx__bar" data-k="(\d+)" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"/g)];
const NB = '\u00a0';
// decoder 的分桶：距离 n = 0 到 31 各自的桶，和第 b = 0 到 31 个桶里最近的距离
const DEC = [...range(0, 15), 16, 16, 16, 17, 17, 18, 18, 18, 19, 19, 19, 20, 20, 20, 20, 21];
const FIRST = [...range(0, 15), 16, 19, 21, 24, 27, 31, 35, 40, 46, 52, 59, 67, 77, 87, 99, 113];
// 最后一行内容分数都一样时，h = 1 到 8 的距离 0 的权重、距离 31 的权重和一半的权重落在的距离
const W0 = {
  t5: ['0.393', '0.220', '0.118', '0.069', '0.048', '0.039', '0.035', '0.033'],
  alibi: ['0.393', '0.221', '0.120', '0.070', '0.049', '0.039', '0.035', '0.033'],
};
const W31 = ['0.000', '0.000', '0.002', '0.010', '0.018', '0.024', '0.028', '0.029'];
const HALF = [1, 2, 5, 9, 12, 14, 15, 15];

describe('the ALiBi slopes and the T5 buckets', () => {
  it('the setting: 32 positions, 8 heads, 32 buckets reaching 128, the switch’s two states and keys', () => {
    expect([PB_T, PB_H, PB_BUCKETS, PB_MAX_DIST]).toEqual([32, 8, 32, 128]);
    expect(PB_METHODS).toEqual(['T5 分桶', 'ALiBi']);
    expect(PB_KEYS).toEqual(['t5', 'alibi']);
    expect([PB_METHOD_INIT, PB_HEAD_INIT]).toEqual([1, 4]);
  });

  it('the slope of head h is 2^(−8h/H): 1/2, 1/4, …, 1/256 for 8 heads, each half the one before', () => {
    expect(range(1, 8).map((h) => pbSlope(h, 8))).toEqual(range(1, 8).map((h) => 1 / 2 ** h));
    // H 换一次：16 个头时从 2^(−1/2) 开始，第 16 个还是 1/256；4 个头时第 2 个是 1/16；1 个头是 1/256
    expect(pbSlope(1, 16)).toBe(2 ** -0.5);
    expect(pbSlope(16, 16)).toBe(1 / 256);
    expect(pbSlope(2, 4)).toBe(1 / 16);
    expect(pbSlope(1, 1)).toBe(1 / 256);
    // 守卫的两侧：h = 1 和 h = H 能过（上面），0、H + 1、1.5 和不是 2 的幂的 H 报错
    for (const bad of [0, 9, 1.5]) expect(() => pbSlope(bad, 8)).toThrow(`head ${bad} out of range 1 to 8`);
    for (const bad of [12, 0, 6, 1.5]) expect(() => pbSlope(1, bad)).toThrow(`the number of heads must be a power of 2 here, got ${bad}`);
  });

  it('the decoder buckets: one per distance below 16, then logarithmic up to 128, everything beyond in the last one; keys after the query share bucket 0', () => {
    expect(range(0, 31).map((n) => t5Bucket(-n, false))).toEqual(DEC);
    expect(range(0, 31).map(t5FirstDistance)).toEqual(FIRST);
    // 最后一个桶从 113 开始，128 和更远的都在里面
    expect([112, 113, 127, 128, 1000].map((n) => t5Bucket(-n, false))).toEqual([30, 31, 31, 31, 31]);
    expect([1, 5, 1000].map((r) => t5Bucket(r, false))).toEqual([0, 0, 0]);
    // 每个桶里最近的距离确实分到这个桶，少 1 就分到前一个桶
    for (const b of range(1, 31)) {
      expect(t5Bucket(-FIRST[b], false)).toBe(b);
      expect(t5Bucket(-(FIRST[b] - 1), false)).toBe(b - 1);
    }
  });

  it('the encoder buckets: 16 a side, offset 0 on the side before the query, so keys after it start at bucket 17; exact below 8, then logarithmic up to 128', () => {
    expect([0, 7, -7, 11, 12, -11, -12, 90, 91, -90, -91, 1000, -1000].map((r) => t5Bucket(r, true))).toEqual([0, 23, 7, 24, 25, 8, 9, 30, 31, 14, 15, 31, 15]);
    expect(range(1, 7).map((r) => t5Bucket(r, true))).toEqual(range(17, 23));
    expect(range(1, 7).map((r) => t5Bucket(-r, true))).toEqual(range(1, 7));
  });

  it('the bucket count and the farthest distance change the buckets', () => {
    expect(range(0, 39).map((n) => t5Bucket(-n, false, 8, 32))).toEqual([0, 1, 2, 3, 4, 4, 4, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, ...Array(20).fill(7)]);
    expect([16, 20, 23, 24, 31, 32, 63, 64, 100].map((n) => t5Bucket(-n, false, 32, 64))).toEqual([16, 18, 20, 20, 23, 24, 31, 31, 31]);
    // 守卫的两侧：桶数 4、最远 17 能过，别的报错
    expect([t5Bucket(-2, false, 4, 3), t5Bucket(-3, false, 4, 3)]).toEqual([2, 3]);
    expect(t5Bucket(-16, false, 32, 17)).toBe(16);
    expect(() => t5Bucket(0.5, false)).toThrow('the relative position must be an integer, got 0.5');
    for (const bad of [6, 0, 2]) expect(() => t5Bucket(-1, false, bad)).toThrow(`the number of buckets must be a positive multiple of 4, got ${bad}`);
    expect(() => t5Bucket(-1, false, 32, 16)).toThrow('max_distance must be larger than 16, got 16');
    expect(() => t5Bucket(-1, true, 32, 8)).toThrow('max_distance must be larger than 8, got 8');
    for (const bad of [32, -1, 1.5]) expect(() => t5FirstDistance(bad)).toThrow(`bucket ${bad} out of range`);
  });
});

describe('the bias and the weights', () => {
  it('ALiBi is −mₕ·(i − j) exactly; the T5 sketch is −mₕ times the nearest distance in the bucket', () => {
    for (const h of range(1, 8))
      for (const [i, j] of [[31, 0], [31, 14], [10, 3], [5, 4]]) {
        expect(pbBias(1, h, i, j)).toBe(-(i - j) / 2 ** h);
        expect(pbBias(0, h, i, j)).toBe(-FIRST[DEC[i - j]] / 2 ** h);
      }
    expect([pbBias(0, 4, 31, 0), pbBias(0, 4, 31, 14), pbBias(0, 4, 31, 13), pbBias(0, 4, 31, 12)]).toEqual([-31 / 16, -1, -1, -19 / 16]);
    expect(pbBias(1, 4, 31, 14)).toBe(-17 / 16);
    expect(pbBias(1, 3, 7, 7) === 0 && pbBias(0, 3, 7, 7) === 0).toBe(true);
    // 守卫的两侧：j = 0、j = i、i = 31 能过（上面），别的报错
    for (const bad of [2, -1, 0.5]) expect(() => pbBias(bad, 1, 1, 0)).toThrow(`the method switch is 0 or 1, got ${bad}`);
    for (const bad of [0, 9]) expect(() => pbBias(1, bad, 1, 0)).toThrow(`head ${bad} out of range 1 to 8`);
    for (const [i, j] of [[32, 0], [4, 5], [3, -1], [1.5, 0], [3, 0.5]]) expect(() => pbBias(1, 1, i, j)).toThrow(`need 0 ≤ j ≤ i < 32, got i = ${i}, j = ${j}`);
  });

  it('the last row’s weights sum to 1; ALiBi’s are geometric, rᵏ(1 − r)/(1 − r³²) with r = e^(−mₕ); T5’s are equal inside a bucket', () => {
    for (const h of range(1, 8)) {
      const r = Math.exp(-1 / 2 ** h);
      const a = pbWeights(1, h);
      const t = pbWeights(0, h);
      expect(a.length).toBe(32);
      // atol 1e-15：两种算法求和的次序不同，差在末位
      a.forEach((x, k) => expect(Math.abs(x - (r ** k * (1 - r)) / (1 - r ** 32))).toBeLessThan(1e-15));
      expect(Math.abs(a.reduce((s, x) => s + x, 0) - 1)).toBeLessThan(1e-15);
      expect(Math.abs(t.reduce((s, x) => s + x, 0) - 1)).toBeLessThan(1e-15);
      for (let k = 1; k < 32; k++) {
        if (DEC[k] === DEC[k - 1]) expect(t[k]).toBe(t[k - 1]);
        else expect(t[k]).toBeLessThan(t[k - 1]);
        expect(a[k]).toBeLessThan(a[k - 1]);
      }
      // 距离 0 到 15 两种一样：T5 的权重只是归一化的分母不同
      expect(Math.abs(t[3] / t[0] - a[3] / a[0])).toBeLessThan(1e-15);
    }
    for (const m of [0, 1]) for (const bad of [0, 9]) expect(() => pbWeights(m, bad)).toThrow(`head ${bad} out of range 1 to 8`);
  });
});

describe('the readouts', () => {
  it('at every head with either method', () => {
    for (const m of [0, 1]) {
      const rs = range(1, 8).map((h) => pbReadouts(m, h));
      expect(rs.map((r) => r.w0)).toEqual(W0[PB_KEYS[m] as 't5' | 'alibi']);
      expect(rs.map((r) => r.w31)).toEqual(W31);
      expect(rs.map((r) => r.half)).toEqual(HALF);
      expect(rs.map((r) => r.slope)).toEqual(range(1, 8).map((h) => `1/${2 ** h}`));
      expect(rs.map((r) => r.far)).toEqual(range(1, 8).map((h) => `−31/${2 ** h}`));
      expect(rs.map((r) => r.wide)).toEqual(Array(8).fill(6));
      expect([rs[2].name, rs[2].key, rs[2].h]).toEqual([PB_METHODS[m], PB_KEYS[m], 3]);
    }
  });

  it('the half mark: the bars up to it hold at least half the weight and the ones before it less', () => {
    for (const m of [0, 1])
      for (const h of range(1, 8)) {
        const w = pbWeights(m, h);
        const half = pbReadouts(m, h).half;
        const upTo = (k: number) => w.slice(0, k + 1).reduce((s, x) => s + x, 0);
        expect(upTo(half)).toBeGreaterThanOrEqual(0.5);
        expect(upTo(half - 1)).toBeLessThan(0.5);
      }
  });

  it('no readout near a rounding midpoint and no running sum near one half', () => {
    let worst = 1;
    let margin = 1;
    for (const m of [0, 1])
      for (const h of range(1, 8)) {
        const w = pbWeights(m, h);
        for (const x of [w[0], w[31]]) worst = Math.min(worst, Math.abs(((x * 1000) % 1) - 0.5));
        let acc = 0;
        for (const x of w) {
          acc += x;
          margin = Math.min(margin, Math.abs(acc - 0.5));
        }
      }
    // 最近的一个离中点 0.013 个末位（第三位小数）；累加的权重离 0.5 最近的差 8 × 10⁻⁵，比各种 libm 的末位差别大得多
    expect(worst).toBeGreaterThan(0.01);
    expect(margin).toBeGreaterThan(5e-5);
  });
});

describe('BiasPlot', () => {
  it('528 cells, one per j ≤ i, row i at y = 28 + 4.4i and column j at x = 44 + 4.4j, each filled e^(bias)', () => {
    for (const [m, h] of [[1, 4], [0, 4], [1, 1], [0, 8]]) {
      const cs = cells(render(m, h));
      expect(cs.length).toBe(528);
      let k = 0;
      for (let i = 0; i < 32; i++)
        for (let j = 0; j <= i; j++) {
          const c = cs[k++];
          expect([Number(c[1]), Number(c[2]), Number(c[3]), Number(c[4]), Number(c[5])]).toEqual([pbxCol(j), pbxRow(i), 4.4, 4.4, pbxFill(pbBias(m, h, i, j))]);
        }
    }
    // ALiBi 第 4 个头的最后一行：距离 17 是 e^(−17/16)；T5 的距离 16、17、18 在一个桶里，都是 e^(−1)
    const last = (m: number) => cells(render(m, 4)).slice(496).map((c) => Number(c[5]));
    expect(last(1)[31 - 17]).toBe(0.346);
    expect([16, 17, 18].map((d) => last(0)[31 - d])).toEqual([0.368, 0.368, 0.368]);
    expect([last(0)[31 - 19], last(0)[0], last(0)[31]]).toEqual([0.305, 0.144, 1]);
    expect(cells(render(1, 1))[1][5]).toBe('0.607');
  });

  it('the frames, the ticks and the names', () => {
    const html = render(1, 4);
    expect(html).toContain('<g class="pbx__mat" data-hl="alibi"><rect class="pbx__hit" x="44" y="28" width="140.8" height="140.8"></rect>');
    expect(html).toContain('<rect class="pbx__frame" x="44" y="28" width="140.8" height="140.8"></rect></g><rect class="pbx__row" x="43" y="163.9" width="142.8" height="5.4"></rect>');
    const ticks = [...html.matchAll(/class="pbx__tick" x="([\d.]+)" y="(\d+)" text-anchor="middle">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])]);
    expect(ticks).toEqual([
      ['0', 46.2, 24],
      ['31', 182.6, 24],
      ...[0, 8, 16, 24, 31].map((k) => [String(k), pbxMid(k), 183]),
    ]);
    const yt = [...html.matchAll(/class="pbx__ytick" x="(\d+)" y="([\d.]+)" text-anchor="end">([^<]*)</g)].map((m) => [m[3], Number(m[1]), Number(m[2])]);
    expect(yt).toEqual([
      ['0', 40, 33.2],
      ['31', 40, 169.6],
      ['0', 212, 171.8],
      ['0.2', 212, 103.8],
      ['0.4', 212, 35.8],
    ]);
    expect([...html.matchAll(/class="pbx__rowname" x="([\d.]+)" y="([\d.]+)"(?: text-anchor="(\w+)")?>([^<]*)</g)].map((m) => [m[4], Number(m[1]), Number(m[2]), m[3] ?? ''])).toEqual([
      ['key 位置 j', 114.4, 24, 'middle'],
      ['i', 40, 101.4, 'end'],
      ['距离 i − j', 385.6, 196, 'end'],
      ['最后一行的权重', 216, 196, ''],
    ]);
    expect(count(html, /class="pbx__grid"/g)).toBe(3);
    expect(html).toContain('<line class="pbx__grid" x1="216" y1="168.8" x2="385.6" y2="168.8"></line>');
    expect(html).toContain('<line class="pbx__grid" x1="216" y1="32.8" x2="385.6" y2="32.8"></line>');
  });

  it('32 bars, one per distance, as tall as the weight; the dashed line right of the bar where half the weight is reached', () => {
    for (const [m, h] of [[0, 4], [1, 4], [1, 1], [0, 8]]) {
      const html = render(m, h);
      const w = pbWeights(m, h);
      const bs = bars(html);
      expect(bs.map((b) => Number(b[1]))).toEqual(range(0, 31));
      bs.forEach((b, k) => expect([Number(b[2]), Number(b[3]), Number(b[4]), Number(b[5])]).toEqual([pbxBar(k), Number((168.8 - pbxH(w[k])).toFixed(2)), 3.9, pbxH(w[k])]));
      const x = Number((216 + (pbReadouts(m, h).half + 1) * 5.3).toFixed(2));
      expect(html).toContain(`<line class="pbx__hitline" x1="${x}" y1="32.8" x2="${x}" y2="168.8"></line><line class="pbx__half" x1="${x}" y1="32.8" x2="${x}" y2="168.8"></line><text class="pbx__hlabel" x="${Number((x + 2).toFixed(2))}" y="28.8">一半</text></g>`);
    }
    const t5 = render(0, 4);
    expect(t5).toContain('<g class="pbx__bars" data-hl="weight"><rect class="pbx__bhit" x="216" y="32.8" width="169.6" height="136"></rect><rect class="pbx__bar" data-k="0" x="216.7" y="145.36" width="3.9" height="23.44"></rect>');
    expect(t5).toContain('<rect class="pbx__bar" data-k="31" x="381" y="165.42" width="3.9" height="3.38"></rect><line class="pbx__hitline" x1="269" ');
    expect(render(1, 1)).toContain('<line class="pbx__half" x1="226.6" ');
  });

  it('with T5, the short lines under the bars mark where each bucket past 15 starts; with ALiBi there are none', () => {
    const lines = (html: string) => [...html.matchAll(/<line class="pbx__bstart" x1="([\d.]+)" y1="([\d.]+)" x2="([\d.]+)" y2="([\d.]+)"/g)].map((m) => m.slice(1).map(Number));
    for (const h of [1, 4, 8]) {
      expect(lines(render(0, h))).toEqual([16, 19, 21, 24, 27, 31].map((k) => [Number((216 + k * 5.3).toFixed(2)), 169.8, Number((216 + k * 5.3).toFixed(2)), 172.8]));
      expect(render(0, h)).toContain('<g class="pbx__buckets" data-hl="t5"><line class="pbx__bstart" x1="300.8" ');
      expect(count(render(1, h), /pbx__bstart|pbx__buckets/g)).toBe(0);
    }
    expect([16, 19, 21, 24, 27, 31]).toEqual(range(16, 21).map(t5FirstDistance));
  });

  it('the keys: t5 or alibi on the matrix and the first readout (and the bucket lines with T5), weight on the bars and the second, slopes on the third', () => {
    const a = render(1, 4);
    const t = render(0, 4);
    expect([count(a, /data-hl="alibi"/g), count(a, /data-hl="t5"/g), count(a, /data-hl="weight"/g), count(a, /data-hl="slopes"/g)]).toEqual([2, 0, 2, 1]);
    expect([count(t, /data-hl="alibi"/g), count(t, /data-hl="t5"/g), count(t, /data-hl="weight"/g), count(t, /data-hl="slopes"/g)]).toEqual([0, 3, 2, 1]);
    for (const html of [a, t]) {
      expect(count(html, /class="pbx__hit"/g)).toBe(1);
      expect(count(html, /class="pbx__bhit"/g)).toBe(1);
      expect(count(html, /class="pbx__hitline"/g)).toBe(1);
    }
    expect(a).toContain('data-method="1" data-h="4"');
    expect(t).toContain('data-method="0" data-h="4"');
  });

  it('the readout rows carry their keys and the numbers', () => {
    const a = render(1, 4);
    expect(['slope', 'far', 'w0', 'w31', 'half'].map((k) => v(a, k))).toEqual(['1/16', '−31/16', '0.070', '0.010', `≤${NB}9`]);
    expect(a).toContain('<p class="pbx__row-read" data-hl="alibi">ALiBi：第 4 个头的斜率 mₕ = <b data-v="slope">1/16</b>，距离 31 处的偏置 <b data-v="far">−31/16</b></p>');
    expect(a).toContain(`<p class="pbx__row-read" data-hl="weight">最后一行内容分数都一样时：距离 0 的权重 <b data-v="w0">0.070</b>，距离 31 的 <b data-v="w31">0.010</b>，一半的权重落在距离 <b data-v="half">≤${NB}9</b> 以内</p>`);
    expect(a).toContain('<p class="pbx__row-read" data-hl="slopes">8 个头的斜率是 1/2、1/4、…、1/256，后一个是前一个的一半</p>');
    const t = render(0, 4);
    expect(t).toContain(`<p class="pbx__row-read" data-hl="t5">T5 分桶：距离 0 到 15 一个距离一个桶，16 到 31 只分到 <b data-v="wide">6${NB}个桶</b>（第 16 到 21 号），偏置是示意</p>`);
    expect(['w0', 'w31', 'half'].map((k) => v(t, k))).toEqual(['0.069', '0.010', `≤${NB}9`]);
    expect(v(t, 'slope')).toBeUndefined();
    expect(['slope', 'far', 'half'].map((k) => v(render(1, 8), k))).toEqual(['1/256', '−31/256', `≤${NB}15`]);
    expect(t).toContain('aria-label="T5 分桶（偏置是示意）、第 4 个头：最后一行内容分数都一样时，距离 0 的权重 0.069，一半的权重落在距离 9 以内"');
    expect(render(1, 2)).toContain('aria-label="ALiBi、第 2 个头：最后一行内容分数都一样时，距离 0 的权重 0.221，一半的权重落在距离 2 以内"');
  });

  it('the geometry: the matrix from (44, 28) down to the bars’ baseline, the bars from x = 216, everything inside the board', () => {
    expect([pbxCol(0), pbxCol(31), pbxRow(0), pbxRow(31)]).toEqual([44, 180.4, 28, 164.4]);
    expect([pbxBar(0), pbxBar(31), pbxMid(0), pbxMid(31)]).toEqual([216.7, 381, 218.65, 382.95]);
    expect([pbxH(0), pbxH(0.25), pbxH(0.4)]).toEqual([0, 85, 136]);
    expect([pbxFill(0), pbxFill(-1), pbxFill(-Infinity), pbxFill(-0.0004)]).toEqual([1, 0.368, 0, 1]);
    expect(PBX.Y0 + PB_T * PBX.C).toBeCloseTo(PBX.BY, 12);
    // 最高的柱子不到 0.4；矩阵的右边和权重的刻度隔开；短线、刻度、名字自上而下不重叠（9px 的数字从基线往上不到 9px），都在画板里
    for (const m of [0, 1]) for (const h of range(1, 8)) expect(Math.max(...pbWeights(m, h))).toBeLessThan(0.4);
    expect(PBX.X0 + PB_T * PBX.C + 10).toBeLessThan(PBX.BX0 - 4 - 16);
    expect(PBX.TICK_Y - 9).toBeGreaterThan(PBX.BY + 4);
    expect(PBX.NAME_Y - PBX.TICK_Y).toBeGreaterThanOrEqual(13);
    expect(PBX.NAME_Y + 3).toBeLessThan(PBX.H);
    expect(PBX.BX0 + PB_T * PBX.BW).toBeLessThan(PBX.W - 10);
    // 守卫的两侧
    for (const bad of [-1, 32, 0.5]) expect(() => pbxCol(bad)).toThrow(`column ${bad} out of range`);
    for (const bad of [-1, 32, 0.5]) expect(() => pbxRow(bad)).toThrow(`row ${bad} out of range`);
    for (const bad of [-1, 32, 1.5]) expect(() => pbxBar(bad)).toThrow(`distance ${bad} out of range`);
    for (const bad of [-0.01, 0.41, NaN]) expect(() => pbxH(bad)).toThrow(`a weight in [0, 0.4], got ${bad}`);
    for (const bad of [0.1, NaN]) expect(() => pbxFill(bad)).toThrow(`a bias of at most 0, got ${bad}`);
  });

  it('the explorer starts at ALiBi, head 4, with the two slider labels and the note’s sentences', () => {
    const html = renderToStaticMarkup(<RelBiasExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="T5 的分桶偏置和 ALiBi 的线性偏置：切换方法、拖动第几个头，看 32 × 32 的偏置矩阵、最后一行的权重随距离怎样变和读数">');
    expect(html).toContain('<p class="pbx__note">设定：32 个位置、8 个头的因果注意力。左边第 i 行是 query 位置 i、第 j 列是 key 位置 j，只画 j ≤ i；每格的填色比例是 e 的偏置次方，也就是内容分数相同时这个偏置把未归一化的权重乘上多少，0 不填、1 填满。ALiBi 的偏置是 −mₕ·(i − j)，第 h 个头的斜率 mₕ = 2^(−8h/H)，8 个头时就是 2^(−h)，按这个设定精确算出。T5 照 transformers v5.27.1 里 decoder 的分桶（单向、32 个桶、最远 128）：距离 0 到 15 一个距离一个桶，往后按对数分桶，图里 16 到 31 落进第 16 到 21 号桶。T5 每个桶的偏置是学出来的，图里取 −mₕ 乘上这个桶里最近的距离，只是示意，看得出哪些距离共用一个偏置，不代表学出来的值。右边是框出的最后一行（i = 31）在内容分数都一样时的权重，按距离 i − j 排，从距离 0 起把权重加起来，加到虚线左边那根柱子时第一次过半；T5 分桶时柱子下面的短线是每个桶开始的距离（16、19、21、24、27、31），同一个桶里的柱子一样高。</p>');
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['方法', 'head h']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['ALiBi', '4']);
    expect(html).toContain('data-method="1" data-h="4"');
    expect(html).toContain('第 h 个头的斜率 mₕ = 2^(−8h/H)，8 个头时就是 2^(−h)，按这个设定精确算出。');
    expect(html).toContain('图里 16 到 31 落进第 16 到 21 号桶。');
    expect(html).toContain('图里取 −mₕ 乘上这个桶里最近的距离，只是示意，看得出哪些距离共用一个偏置，不代表学出来的值。');
    expect(html).toContain('T5 分桶时柱子下面的短线是每个桶开始的距离（16、19、21、24、27、31），同一个桶里的柱子一样高。');
    expect(html).not.toContain('<!--');
  });

  it('PB_PARAMS: the switch has two states and the head slider runs 1 to 8, with every step’s format', () => {
    expect(PB_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(PB_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([['m', '方法', 0, 1, 1], ['h', 'head h', 1, 8, 4]]);
    expect([0, 1].map((i) => PB_PARAMS[0].format(i))).toEqual(['T5 分桶', 'ALiBi']);
    expect(range(1, 8).map((i) => PB_PARAMS[1].format(i))).toEqual(range(1, 8).map(String));
  });
});
