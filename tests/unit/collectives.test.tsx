import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import CollectivesExplorer, { CL_PARAMS, CollectivesPlot } from '../../src/components/viz/CollectivesExplorer';
import {
  CL_ALGOS,
  CL_ALPHA_I,
  CL_ALPHA_O,
  CL_BETA_I,
  CL_BETA_O,
  CL_BIG,
  CL_BWD,
  CL_CAPS,
  CL_DDP_N,
  CL_G,
  CL_INIT,
  CL_NS,
  CL_SIZES,
  CL_SMALL,
  CLX,
  clBest,
  clBuckets,
  clCross,
  clCurve,
  clFmtSize,
  clFmtTime,
  clReadouts,
  clTime,
  clTimeline,
  clxBands,
  clxT,
  clxX,
  clxY,
  type ClAlgo,
} from '../../src/lib/collectives';

const render = (ni: number, ci: number) => renderToStaticMarkup(<CollectivesPlot ni={ni} ci={ci} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const NB = '\u00a0';
// 每一档卡数（16 到 1024）的读数：ring、recursive doubling、分层在 1 KiB 和 1 GiB 时的时间，recursive doubling 和分层的交点
const TABLE_N = [
  '600 µs/58.2 ms/26.0 µs/46.1 ms/68.0 µs/12.9 ms/1.29 MiB',
  '1.24 ms/60.8 ms/46.1 µs/76.8 ms/148 µs/14.9 ms/1.68 MiB',
  '2.52 ms/63.0 ms/66.1 µs/108 ms/308 µs/16.0 ms/2.70 MiB',
  '5.08 ms/66.0 ms/86.1 µs/138 ms/628 µs/16.8 ms/4.55 MiB',
  '10.2 ms/71.4 ms/106 µs/169 ms/1.27 ms/17.7 ms/7.80 MiB',
  '20.4 ms/81.8 ms/126 µs/200 ms/2.55 ms/19.1 ms/13.5 MiB',
  '40.9 ms/102 ms/146 µs/231 ms/5.11 ms/21.7 ms/23.8 MiB',
];
// 每一档桶的上限（4、16、25、64、256 MiB）的读数：桶数/各桶的大小/反向/通信合计/反向结束以后还要等的时间
const TABLE_CAP = [
  '12/16、8、16、8、16、8、16、8、16、8、16、8/4.32 ms/5.90 ms/2.06 ms',
  '7/16、24、24、24、24、24、8/4.32 ms/4.36 ms/866 µs',
  '4/40、32、40、32/4.32 ms/3.44 ms/798 µs',
  '3/64、72、8/4.32 ms/3.13 ms/1.60 ms',
  '1/144/4.32 ms/2.51 ms/2.51 ms',
];
const left = (ni: number, ci: number) => {
  const r = clReadouts(ni, ci);
  return [r.ringS, r.ringB, r.rdS, r.rdB, r.hierS, r.hierB, r.cross].join('/').replaceAll(NB, ' ');
};
const right = (ni: number, ci: number) => {
  const r = clReadouts(ni, ci);
  return [r.buckets, r.sizes, r.bwd, r.comm, r.exposed].join('/').replaceAll(NB, ' ');
};
const pts = (a: ClAlgo, n: number) =>
  clCurve(a, n)
    .map(([m, t]) => `${clxX(m)},${clxY(t)}`)
    .join(' ');
/** 三位有效数字时离四舍五入的中点有多远（以最后一位为单位，0.5 是正好在一位上，0 是正好在中点上） */
const midDist = (x: number) => {
  const u = 10 ** (Math.floor(Math.log10(x)) - 2);
  const f = x / u - Math.floor(x / u);
  return Math.abs(f - 0.5);
};

describe('three all-reduce algorithms on a two-level α-β model (示意 constants)', () => {
  it('the settings, the constants and the sliders’ start: 64 GPUs, a 25 MiB bucket cap', () => {
    expect(CL_NS).toEqual([16, 32, 64, 128, 256, 512, 1024]);
    expect(CL_CAPS).toEqual([4, 16, 25, 64, 256]);
    expect(CL_INIT).toEqual({ n: 2, cap: 2 });
    expect([CL_NS[CL_INIT.n], CL_CAPS[CL_INIT.cap]]).toEqual([64, 25]);
    expect([CL_G, CL_ALPHA_I, CL_BETA_I, CL_ALPHA_O, CL_BETA_O, CL_BWD, CL_DDP_N, CL_SMALL, CL_BIG]).toEqual([8, 2, 5, 20, 30, 30, 64, 1 / 1024, 1024]);
    expect(CL_SIZES).toEqual([16, 8, 16, 8, 16, 8, 16, 8, 16, 8, 16, 8]);
    expect(CL_SIZES.reduce((s, x) => s + x, 0)).toBe(144);
    expect(CL_ALGOS).toEqual(['ring', 'rd', 'hier']);
  });

  it('each time is a latency term plus a bandwidth term linear in M, with the coefficients of the three algorithms', () => {
    for (const n of CL_NS) {
      const k = Math.log2(n / 8);
      // 两个 2 的幂的消息上 T(1) 和 T(2) 都是精确的二进制小数：延迟项是 2T(1) − T(2)，带宽项的系数是 T(2) − T(1)
      const lat = (a: ClAlgo) => 2 * clTime(a, n, 1) - clTime(a, n, 2);
      const bw = (a: ClAlgo) => clTime(a, n, 2) - clTime(a, n, 1);
      // ring：2(N − 1) 步，每步等跨节点的一跳；每张卡收发 2(N − 1)/N 条消息
      expect(lat('ring')).toBe(2 * (n - 1) * 20);
      expect(bw('ring')).toBe(((2 * (n - 1)) / n) * 30);
      // recursive doubling：节点内 log₂8 = 3 步、跨节点 log₂(N/8) 步，每步整条消息
      expect(lat('rd')).toBe(3 * 2 + k * 20);
      expect(bw('rd')).toBe(3 * 5 + k * 30);
      // 分层：节点内 reduce-scatter 和 all-gather 各 7 步、每步 M/8；跨节点 ring 2(N/8 − 1) 步，每步 (M/8)/(N/8) = M/N
      expect(lat('hier')).toBe(2 * 7 * 2 + 2 * (n / 8 - 1) * 20);
      expect(bw('hier')).toBe(((2 * 7) / 8) * 5 + ((2 * (n / 8 - 1)) / n) * 30);
      // 分层在 g 个跨节点的环上各传 M/g：跨节点的带宽项是 ring 的 (N/8 − 1)/(N − 1)（两边按不同的次序乘除，容一个末位；实测差 0）
      expect(Math.abs((bw('hier') - ((2 * 7) / 8) * 5) / bw('ring') - (n / 8 - 1) / (n - 1))).toBeLessThan(1e-15);
    }
    // 16 卡（两个节点）时：ring 600 + 56.25 M，recursive doubling 26 + 45 M，分层 68 + 12.5 M（µs，M 按 MiB）
    expect([clTime('ring', 16, 4), clTime('rd', 16, 4), clTime('hier', 16, 4)]).toEqual([825, 206, 118]);
    // 1024 卡上 1 GiB 和 2⁻³⁰ MiB 的时间之差，就是分层的带宽项乘上两者之差（实测差 0）
    expect(clTime('hier', 1024, 1024) - clTime('hier', 1024, 0.5 ** 30)).toBe((((2 * 7) / 8) * 5 + ((2 * 127) / 1024) * 30) * (1024 - 0.5 ** 30));
  });

  it('recursive doubling wins small messages, the hierarchical one large ones, and the flat ring never wins', () => {
    for (const n of CL_NS) {
      const c = clCross(n);
      // 交点上两者相等：实测最多差 2.2 × 10⁻¹⁶（相对，一个 ulp），10⁻¹² 留余地
      expect(Math.abs(clTime('rd', n, c) / clTime('hier', n, c) - 1)).toBeLessThan(1e-12);
      expect(clTime('rd', n, c * 0.99)).toBeLessThan(clTime('hier', n, c * 0.99));
      expect(clTime('rd', n, c * 1.01)).toBeGreaterThan(clTime('hier', n, c * 1.01));
      expect(clBest(n, CL_SMALL)).toBe('rd');
      expect(clBest(n, CL_BIG)).toBe('hier');
      expect(clBest(n, c * 0.99)).toBe('rd');
      expect(clBest(n, c * 1.01)).toBe('hier');
      for (const [m, t] of clCurve('ring', n)) expect(t).toBeGreaterThan(Math.min(clTime('rd', n, m), clTime('hier', n, m)));
      // 1 KiB 时 ring 比分层慢，1 GiB 时 32 卡以上比 recursive doubling 快
      expect(clTime('ring', n, CL_SMALL)).toBeGreaterThan(clTime('hier', n, CL_SMALL));
      if (n >= 32) expect(clTime('ring', n, CL_BIG)).toBeLessThan(clTime('rd', n, CL_BIG));
    }
    expect(CL_NS.map(clCross).map((c) => Number(c.toFixed(4)))).toEqual([1.2923, 1.6825, 2.6983, 4.5463, 7.7995, 13.5408, 23.7634]);
    // 16 卡：交点是 (68 − 26)/(45 − 12.5) = 42/32.5 MiB（实测差 0）
    expect(clCross(16)).toBe(42 / 32.5);
  });

  it('the guards on the GPU count, the message size and the algorithm', () => {
    for (const bad of [8, 12, 24, 1000, 16.5, NaN, Infinity]) {
      expect(() => clTime('ring', bad, 1)).toThrow(`the GPU count is a power of 2, at least 16 (two nodes of 8), got ${bad}`);
      expect(() => clCross(bad)).toThrow(`the GPU count is a power of 2, at least 16 (two nodes of 8), got ${bad}`);
    }
    expect(clTime('ring', 2048, 1)).toBe(2 * 2047 * (20 + 30 / 2048));
    for (const bad of [0, -1, NaN, Infinity]) expect(() => clTime('rd', 64, bad)).toThrow(`a message size must be a positive finite number of MiB, got ${bad}`);
    expect(() => clTime('tree' as ClAlgo, 64, 1)).toThrow('the algorithm is one of ring, rd, hier, got tree');
    expect(() => clCurve('tree' as ClAlgo, 64)).toThrow('the algorithm is one of ring, rd, hier, got tree');
  });
});

describe('DDP buckets on 64 GPUs', () => {
  it('a bucket takes whole tensors in order and closes once it reaches the cap (≥, not >)', () => {
    const sizes = (cap: number) => clBuckets(CL_SIZES, cap).map((b) => b.reduce((s, i) => s + CL_SIZES[i], 0));
    expect(CL_CAPS.map(sizes)).toEqual([[16, 8, 16, 8, 16, 8, 16, 8, 16, 8, 16, 8], [16, 24, 24, 24, 24, 24, 8], [40, 32, 40, 32], [64, 72, 8], [144]]);
    // 上限 16 时第一个张量正好 16，自成一桶；64 时前五个正好 64
    expect(clBuckets(CL_SIZES, 16)[0]).toEqual([0]);
    expect(clBuckets(CL_SIZES, 64)[0]).toEqual([0, 1, 2, 3, 4]);
    expect(clBuckets(CL_SIZES, 25)).toEqual([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]);
    // 比上限大的张量不拆开：自成一桶；最后不满的桶照样发
    expect(clBuckets([30, 1, 1], 25)).toEqual([[0], [1, 2]]);
    expect(clBuckets([1, 30, 2], 25)).toEqual([[0, 1], [2]]);
    expect(clBuckets([25], 25)).toEqual([[0]]);
    for (const bad of [0, -1, NaN, Infinity]) expect(() => clBuckets(CL_SIZES, bad)).toThrow(`a bucket cap must be a positive finite number of MiB, got ${bad}`);
    for (const bad of [[], [1, 0], [1, -2], [NaN], [Infinity]]) expect(() => clBuckets(bad, 25)).toThrow('the gradient sizes must be a non-empty list of positive finite numbers');
  });

  it('the timeline: a bucket starts when its last gradient is ready and the previous bucket is done', () => {
    const tl = clTimeline(25);
    expect(tl.buckets).toEqual([
      { size: 40, ready: 1200, start: 1200, end: 2120.5, algo: 'hier' },
      { size: 32, ready: 2160, start: 2160, end: 2958, algo: 'hier' },
      { size: 40, ready: 3360, start: 3360, end: 4280.5, algo: 'hier' },
      { size: 32, ready: 4320, start: 4320, end: 5118, algo: 'hier' },
    ]);
    expect([tl.bwd, tl.comm, tl.end, tl.exposed]).toEqual([4320, 3437, 5118, 798]);
    // 上限 4 MiB 时通信排队：第二个桶 720 µs 就绪，要等第一个桶 1033 µs 结束
    const q = clTimeline(4);
    expect(q.buckets.slice(0, 2)).toEqual([
      { size: 16, ready: 480, start: 480, end: 1033, algo: 'hier' },
      { size: 8, ready: 720, start: 1033, end: 1463.5, algo: 'hier' },
    ]);
    for (const cap of CL_CAPS) {
      const t = clTimeline(cap);
      let prev = 0;
      for (const b of t.buckets) {
        expect(b.start).toBe(Math.max(b.ready, prev));
        expect(b.end - b.start).toBe(clTime('hier', 64, b.size));
        // 桶都比 64 卡的交点（2.70 MiB）大，最快的都是分层
        expect(b.algo).toBe(clBest(64, b.size));
        prev = b.end;
      }
      expect(t.end).toBe(prev);
      expect(t.exposed).toBe(t.end - 4320);
      expect(t.comm).toBe(t.buckets.reduce((s, b) => s + b.end - b.start, 0));
      expect(t.buckets.at(-1)!.ready).toBe(4320);
    }
    // 暴露的通信随上限先降后升，25 MiB 最少
    expect(CL_CAPS.map((c) => clTimeline(c).exposed)).toEqual([2061, 866, 798, 1601, 2513]);
  });
});

describe('readouts', () => {
  it('the formats: three significant digits, µs below 1000, then ms, then s; the crossover in MiB', () => {
    expect([1, 26.0372, 999.4, 999.6, 1000, 4320, 999_400, 999_600, 2.5e6].map(clFmtTime)).toEqual([
      `1.00${NB}µs`,
      `26.0${NB}µs`,
      `999${NB}µs`,
      `1.00${NB}ms`,
      `1.00${NB}ms`,
      `4.32${NB}ms`,
      `999${NB}ms`,
      `1.00${NB}s`,
      `2.50${NB}s`,
    ]);
    // 只收到 999.5e6 µs、999.5 MiB 为止：再大 toPrecision(3) 就进位成 1.00e+3
    expect([999_499_999, 999.4].map((x, i) => (i ? clFmtSize : clFmtTime)(x))).toEqual([`999${NB}s`, `999${NB}MiB`]);
    for (const bad of [0.99, 999.5e6, 1e9, NaN, -1]) expect(() => clFmtTime(bad)).toThrow(`a time in [1, 999.5e6) µs, got ${bad}`);
    expect([1, 2.698257, 23.76, 999.4].map(clFmtSize)).toEqual([`1.00${NB}MiB`, `2.70${NB}MiB`, `23.8${NB}MiB`, `999${NB}MiB`]);
    for (const bad of [0.99, 999.5, 1000, NaN]) expect(() => clFmtSize(bad)).toThrow(`a size in [1, 999.5) MiB, got ${bad}`);
  });

  it('every setting: the left readouts follow the GPU count, the right ones the bucket cap', () => {
    for (let ni = 0; ni < CL_NS.length; ni++)
      for (let ci = 0; ci < CL_CAPS.length; ci++) {
        expect(left(ni, ci)).toBe(TABLE_N[ni]);
        expect(right(ni, ci)).toBe(TABLE_CAP[ci]);
        const r = clReadouts(ni, ci);
        expect([r.n, r.cap]).toEqual([String(CL_NS[ni]), String(CL_CAPS[ci])]);
        // 画板的 aria-label 在每个设定上都跟着卡数、上限和读数变；数和单位、计数词之间是不断行的空格
        const cross = TABLE_N[ni].split('/')[6];
        const [buckets, , , comm, exposed] = TABLE_CAP[ci].split('/');
        const nb = (x: string) => x.replace(' ', NB);
        expect(render(ni, ci)).toContain(`aria-label="${CL_NS[ni]}${NB}张卡：消息小于 ${nb(cross)} 时 recursive doubling 最快，再大分层最快；64${NB}张卡、桶的上限 ${CL_CAPS[ci]}${NB}MiB 时 ${buckets}${NB}个桶，通信合计 ${nb(comm)}，反向结束以后还要等 ${nb(exposed)}"`);
      }
    for (const bad of [-1, 7, 1.5, NaN]) expect(() => clReadouts(bad, 2)).toThrow(`the GPU switch is an integer in [0, 6], got ${bad}`);
    for (const bad of [-1, 5, 0.5, NaN]) expect(() => clReadouts(2, bad)).toThrow(`the bucket switch is an integer in [0, 4], got ${bad}`);
  });

  it('no readout sits near a rounding midpoint (at least 0.03 of the last digit away)', () => {
    const raw: number[] = [];
    for (const n of CL_NS) {
      for (const a of CL_ALGOS) raw.push(clTime(a, n, CL_SMALL), clTime(a, n, CL_BIG));
      raw.push(clCross(n));
    }
    for (const cap of CL_CAPS) {
      const t = clTimeline(cap);
      raw.push(t.comm, t.exposed, t.bwd);
    }
    // 毫秒的读数在 TypeScript 里先除以 1000：按除过的数量
    const shown = raw.map((x) => (x >= 999.5 && x < 1e6 ? x / 1000 : x));
    expect(Math.min(...shown.map(midDist))).toBeGreaterThan(0.03);
    expect(raw.length).toBe(7 * 7 + 5 * 3);
  });
});

describe('CollectivesPlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect([2 ** -10, 2 ** -5, 1, 2 ** 5, 2 ** 10].map(clxX)).toEqual([34, 71.5, 109, 146.5, 184]);
    expect([10, 100, 1e3, 1e4, 1e5, 1e6].map(clxY)).toEqual([146, 121.2, 96.4, 71.6, 46.8, 22]);
    expect([0, 1200, 4320, 7000].map(clxT)).toEqual([236, 261.71, 328.57, 386]);
    for (const bad of [2 ** -10.01, 1025, NaN]) expect(() => clxX(bad)).toThrow(`a message size in [1/1024, 1024] MiB, got ${bad}`);
    for (const bad of [9.99, 1e6 + 1, NaN]) expect(() => clxY(bad)).toThrow(`a time in [10, 1e6] µs, got ${bad}`);
    for (const bad of [-1, 7001, NaN]) expect(() => clxT(bad)).toThrow(`a time in [0, 7000] µs, got ${bad}`);
    expect(CLX).toEqual({ W: 400, H: 212, LX: 34, LW: 150, RX: 236, RW: 150, XMIN: -10, XMAX: 10, YMIN: 1, YMAX: 6, TMAX: 7000, PY: 22, PH: 124, BWD_Y: 40, COMM_Y: 84, BAR_H: 14, EXP_Y: 110, HB: 6, TICK_Y: 157, NAME_Y: 169, LEGEND_Y: 189, LEGEND_Y2: 205 });
    // 左边横轴的「1 GiB」往左写，右端在框的右边 184；右边的纵轴名「反向」「通信」（9px，约宽 18）右对齐在 233，左端离 184 还有 30
    expect(CLX.LX + CLX.LW + 30 + 18 + 3).toBeLessThanOrEqual(CLX.RX);
    // 两个标题（10px，各 15、16 个字左右）都在自己那一格里
    expect(CLX.LX + 15 * 10).toBeLessThanOrEqual(CLX.RX);
    expect(CLX.RX + 15 * 10).toBeLessThanOrEqual(CLX.W);
    // 反向、通信两行和暴露的那一截一行一行往下，不重叠，都在框里
    expect(CLX.BWD_Y + CLX.BAR_H).toBeLessThan(CLX.COMM_Y);
    expect(CLX.COMM_Y + CLX.BAR_H).toBeLessThan(CLX.EXP_Y);
    expect(CLX.EXP_Y + 6).toBeLessThan(CLX.PY + CLX.PH);
    // 刻度的字框在框的下面；两行图例和横轴的名字、彼此都隔 14 以上，第二行的字框离画板的下边还要 2
    expect(CLX.TICK_Y - 9).toBeGreaterThan(CLX.PY + CLX.PH);
    expect(CLX.LEGEND_Y - CLX.NAME_Y).toBeGreaterThanOrEqual(16);
    expect(CLX.LEGEND_Y2 - CLX.LEGEND_Y).toBeGreaterThanOrEqual(14);
    expect(CLX.LEGEND_Y2 + 2.7 + 2).toBeLessThanOrEqual(CLX.H);
    // 所有时间都在纵轴里，右边的时间线在 7 ms 里
    for (const n of CL_NS) for (const a of CL_ALGOS) for (const [, t] of clCurve(a, n)) expect(t >= 10 && t <= 1e6).toBe(true);
    expect(Math.max(...CL_CAPS.map((c) => clTimeline(c).end))).toBe(6833);
  });

  it('the curves: 161 points from 1 KiB to 1 GiB, and the hit bands that do not overlap at the sample points', () => {
    for (const n of CL_NS) {
      for (const a of CL_ALGOS) {
        const c = clCurve(a, n);
        expect(c.length).toBe(161);
        expect(c[0]).toEqual([2 ** -10, clTime(a, n, 2 ** -10)]);
        expect(c[80]).toEqual([1, clTime(a, n, 1)]);
        expect(c[160]).toEqual([1024, clTime(a, n, 1024)]);
      }
      const bands = clxBands(n);
      const parse = (a: ClAlgo) => {
        const p = bands[a].split(' ').map((s) => s.split(',').map(Number));
        expect(p.length).toBe(322);
        return p.slice(0, 161).map(([x, top], i) => ({ x, top, bot: p[321 - i][1] }));
      };
      const b = Object.fromEntries(CL_ALGOS.map((a) => [a, parse(a)])) as Record<ClAlgo, { x: number; top: number; bot: number }[]>;
      const ys = Object.fromEntries(CL_ALGOS.map((a) => [a, clCurve(a, n).map(([, t]) => clxY(t))])) as Record<ClAlgo, number[]>;
      for (let i = 0; i < 161; i++)
        for (const a of CL_ALGOS) {
          const { x, top, bot } = b[a][i];
          expect(x).toBe(clxX(clCurve(a, n)[i][0]));
          // 上沿是 y − 6 和上面每条线到这条线的中点里最低的一个，下沿同理（clxBands 按 0.001 取整）
          const above = CL_ALGOS.filter((o) => o !== a && ys[o][i] <= ys[a][i]).map((o) => (ys[o][i] + ys[a][i]) / 2);
          const below = CL_ALGOS.filter((o) => o !== a && ys[o][i] >= ys[a][i]).map((o) => (ys[o][i] + ys[a][i]) / 2);
          expect(top).toBe(Number(Math.max(ys[a][i] - CLX.HB, ...above).toFixed(3)));
          expect(bot).toBe(Number(Math.min(ys[a][i] + CLX.HB, ...below).toFixed(3)));
          // 带子包住自己的线，上下各不超过 6
          expect(top).toBeLessThanOrEqual(ys[a][i] + 1e-9);
          expect(bot).toBeGreaterThanOrEqual(ys[a][i] - 1e-9);
          expect(ys[a][i] - top).toBeLessThanOrEqual(CLX.HB + 1e-9);
          expect(bot - ys[a][i]).toBeLessThanOrEqual(CLX.HB + 1e-9);
          // 和别的带子不重叠
          for (const o of CL_ALGOS) if (o !== a) expect(Math.min(bot, b[o][i].bot) - Math.max(top, b[o][i].top)).toBeLessThanOrEqual(1e-9);
        }
      // 64 卡、1 MiB 处：ring 的带子不剪（上下各 6），recursive doubling 和分层的带子在两条线的中点 111.99 相接
      if (n === 64) expect(CL_ALGOS.map((a) => [b[a][80].top, b[a][80].bot])).toEqual([[80.2, 92.2], [111.99, 121.42], [102.56, 111.99]]);
      // 每块热区都有面积：一半以上的点上宽度不小于 4
      for (const a of CL_ALGOS) expect(b[a].filter(({ top, bot }) => bot - top >= 4).length).toBeGreaterThan(80);
    }
  });

  it('the frames, the grid, the ticks, the titles and the row names', () => {
    const h = render(2, 2);
    expect(h).toContain('<text class="clx__title" x="34" y="16">64 卡 all-reduce 的时间</text><text class="clx__title" x="236" y="16">64 卡上的 DDP：反向和通信</text>');
    expect(render(6, 0)).toContain('<text class="clx__title" x="34" y="16">1024 卡 all-reduce 的时间</text><text class="clx__title" x="236" y="16">64 卡上的 DDP：反向和通信</text>');
    expect(h).toContain(
      '<rect class="clx__frame" x="34" y="22" width="150" height="124"></rect><line class="clx__grid" x1="34" y1="121.2" x2="184" y2="121.2"></line><line class="clx__grid" x1="34" y1="96.4" x2="184" y2="96.4"></line><line class="clx__grid" x1="34" y1="71.6" x2="184" y2="71.6"></line><line class="clx__grid" x1="34" y1="46.8" x2="184" y2="46.8"></line><rect class="clx__frame" x="236" y="22" width="150" height="124"></rect>',
    );
    expect([...h.matchAll(/class="clx__ytick" x="([^"]+)" y="([^"]+)" text-anchor="end">([^<]*)</g)].map((m) => `${m[3]}@${m[1]},${m[2]}`)).toEqual([
      '10 µs@31,149',
      '0.1 ms@31,124.2',
      '1 ms@31,99.4',
      '10 ms@31,74.6',
      '0.1 s@31,49.8',
      '1 s@31,25',
      '反向@233,50',
      '通信@233,94',
    ]);
    expect([...h.matchAll(/class="clx__tick" x="([^"]+)" y="([^"]+)" text-anchor="(\w+)">([^<]*)</g)].map((m) => `${m[4]}@${m[1]},${m[2]} ${m[3]}`)).toEqual([
      '1 KiB@34,157 start',
      '1 MiB@109,157 middle',
      '1 GiB@184,157 end',
      '0 ms@236,157 start',
      '2 ms@278.86,157 middle',
      '4 ms@321.71,157 middle',
      '6 ms@364.57,157 middle',
      '每张卡的消息（对数刻度）@109,169 middle',
      '时间@311,169 middle',
    ]);
  });

  it('the groups in drawing order: ring, rd, hier, bwd, comm, exposed, and cross last; the backward end outside every group', () => {
    for (let ni = 0; ni < CL_NS.length; ni++)
      for (let ci = 0; ci < CL_CAPS.length; ci++) {
        const n = CL_NS[ni];
        const tl = clTimeline(CL_CAPS[ci]);
        const bands = clxBands(n);
        const curves = CL_ALGOS.map((a) => `<g class="clx__set clx__set--${a}" data-hl="${a}"><polygon class="clx__hitband" points="${bands[a]}"></polygon><polyline class="clx__curve clx__curve--${a}" points="${pts(a, n)}"></polyline></g>`).join('');
        let prev = 0;
        const bwd = tl.buckets
          .map((b, i) => {
            const x0 = clxT(prev);
            prev = b.ready;
            return `<rect class="clx__seg clx__seg--bwd clx__seg--${i % 2 ? 'b' : 'a'}" x="${x0}" y="40" width="${Number((clxT(b.ready) - x0).toFixed(2))}" height="14"></rect>`;
          })
          .join('');
        const comm = tl.buckets.map((b, i) => `<rect class="clx__seg clx__seg--comm clx__seg--${i % 2 ? 'b' : 'a'}" x="${clxT(b.start)}" y="84" width="${Number((clxT(b.end) - clxT(b.start)).toFixed(2))}" height="14"></rect>`).join('');
        const exp = `<rect class="clx__exposed" x="328.57" y="110" width="${Number((clxT(tl.end) - 328.57).toFixed(2))}" height="6"></rect>`;
        const c = clCross(n);
        const cross = `<circle class="clx__hitring" cx="${clxX(c)}" cy="${clxY(clTime('rd', n, c))}" r="7"></circle><circle class="clx__ring" cx="${clxX(c)}" cy="${clxY(clTime('rd', n, c))}" r="4"></circle>`;
        expect(render(ni, ci)).toContain(
          `通信</text><line class="clx__end" x1="328.57" y1="22" x2="328.57" y2="146"></line>${curves}<g class="clx__set clx__set--bwd" data-hl="bwd">${bwd}</g><g class="clx__set clx__set--comm" data-hl="comm">${comm}</g><g class="clx__set clx__set--exposed" data-hl="exposed">${exp}</g><g class="clx__set clx__set--cross" data-hl="cross">${cross}</g><g class="clx__key">`,
        );
      }
    // 默认（64 卡、25 MiB）：四个桶的反向段从 236 起接着画，通信段在各自就绪的地方开始，暴露的那一截从 4.32 ms 到 5.118 ms
    const h = render(2, 2);
    expect(h).toContain(
      '<rect class="clx__seg clx__seg--bwd clx__seg--a" x="236" y="40" width="25.71" height="14"></rect><rect class="clx__seg clx__seg--bwd clx__seg--b" x="261.71" y="40" width="20.58" height="14"></rect><rect class="clx__seg clx__seg--bwd clx__seg--a" x="282.29" y="40" width="25.71" height="14"></rect><rect class="clx__seg clx__seg--bwd clx__seg--b" x="308" y="40" width="20.57" height="14"></rect>',
    );
    expect(h).toContain(
      '<rect class="clx__seg clx__seg--comm clx__seg--a" x="261.71" y="84" width="19.73" height="14"></rect><rect class="clx__seg clx__seg--comm clx__seg--b" x="282.29" y="84" width="17.1" height="14"></rect><rect class="clx__seg clx__seg--comm clx__seg--a" x="308" y="84" width="19.73" height="14"></rect><rect class="clx__seg clx__seg--comm clx__seg--b" x="328.57" y="84" width="17.1" height="14"></rect>',
    );
    expect(h).toContain('<rect class="clx__exposed" x="328.57" y="110" width="17.1" height="6"></rect>');
    expect(h).toContain('<circle class="clx__ring" cx="119.74" cy="107.73" r="4"></circle>');
    // 交点随卡数右移：16 卡 1.29 MiB，1024 卡 23.8 MiB
    expect([0, 6].map((ni) => /<circle class="clx__ring" cx="([^"]+)"/.exec(render(ni, 2))?.[1])).toEqual(['111.77', '143.28']);
  });

  it('the legend pairs in two rows, and each key on one figure group and one readout row', () => {
    const h = render(2, 2);
    expect(h).toContain(
      '<g class="clx__key"><g class="clx__pair clx__pair--ring"><line class="clx__swatch clx__curve clx__curve--ring" x1="4" y1="186" x2="16" y2="186"></line><text class="clx__name" x="20" y="189">ring</text></g><g class="clx__pair clx__pair--rd"><line class="clx__swatch clx__curve clx__curve--rd" x1="48" y1="186" x2="60" y2="186"></line><text class="clx__name" x="64" y="189">recursive doubling</text></g><g class="clx__pair clx__pair--hier"><line class="clx__swatch clx__curve clx__curve--hier" x1="170" y1="186" x2="182" y2="186"></line><text class="clx__name" x="186" y="189">分层</text></g><g class="clx__pair clx__pair--cross"><circle class="clx__swatch clx__ring" cx="226" cy="186" r="3"></circle><text class="clx__name" x="236" y="189">交点</text></g><g class="clx__pair clx__pair--bwd"><rect class="clx__swatch clx__seg clx__seg--bwd clx__seg--a" x="4" y="197" width="12" height="8"></rect><text class="clx__name" x="20" y="205">反向</text></g><g class="clx__pair clx__pair--comm"><rect class="clx__swatch clx__seg clx__seg--comm clx__seg--a" x="54" y="197" width="12" height="8"></rect><text class="clx__name" x="70" y="205">通信</text></g><g class="clx__pair clx__pair--exposed"><rect class="clx__swatch clx__exposed" x="104" y="199" width="12" height="5"></rect><text class="clx__name" x="120" y="205">反向结束后的通信</text></g><g class="clx__pair clx__pair--end"><line class="clx__swatch clx__end" x1="220" y1="197" x2="220" y2="206"></line><text class="clx__name" x="230" y="205">反向结束</text></g></g>',
    );
    for (const [ni, ci] of [[2, 2], [0, 0], [6, 4]]) {
      const r = render(ni, ci);
      for (const key of ['ring', 'rd', 'hier', 'cross', 'bwd', 'comm', 'exposed']) expect(count(r, new RegExp(`data-hl="${key}"`, 'g'))).toBe(2);
      expect(count(r, /data-hl=/g)).toBe(14);
      expect(count(r, /class="clx__hitband"/g)).toBe(3);
      expect(count(r, /class="clx__hitring"/g)).toBe(1);
      expect(count(r, /class="clx__end"/g)).toBe(1);
      expect(count(r, /<text /g)).toBe(2 + 8 + 9 + 8);
      expect(r).not.toContain('<!--');
    }
    expect(count(render(2, 0), /class="clx__seg clx__seg--comm/g)).toBe(12);
    expect(count(render(2, 4), /class="clx__seg clx__seg--bwd/g)).toBe(1);
  });

  it('the readout rows carry their keys and the numbers, and the aria-label says the same', () => {
    const h = render(2, 2);
    expect(['ringS', 'ringB', 'rdS', 'rdB', 'hierS', 'hierB', 'cross', 'bwd', 'buckets', 'sizes', 'comm', 'exposed'].map((k) => v(h, k))).toEqual([
      `2.52${NB}ms`,
      `63.0${NB}ms`,
      `66.1${NB}µs`,
      `108${NB}ms`,
      `308${NB}µs`,
      `16.0${NB}ms`,
      `2.70${NB}MiB`,
      `4.32${NB}ms`,
      '4',
      '40、32、40、32',
      `3.44${NB}ms`,
      `798${NB}µs`,
    ]);
    expect(h).toContain(`<p class="clx__row-read" data-hl="ring">ring：1${NB}KiB 时 <b data-v="ringS">2.52${NB}ms</b>，1${NB}GiB 时 <b data-v="ringB">63.0${NB}ms</b></p>`);
    expect(h).toContain(`<p class="clx__row-read" data-hl="rd">recursive doubling：<b data-v="rdS">66.1${NB}µs</b>、<b data-v="rdB">108${NB}ms</b></p>`);
    expect(h).toContain(`<p class="clx__row-read" data-hl="hier">分层：<b data-v="hierS">308${NB}µs</b>、<b data-v="hierB">16.0${NB}ms</b></p>`);
    expect(h).toContain(`<p class="clx__row-read" data-hl="cross">消息小于 <b data-v="cross">2.70${NB}MiB</b> 时 recursive doubling 最快，再大分层最快</p>`);
    expect(h).toContain(`<p class="clx__row-read" data-hl="bwd">反向 <b data-v="bwd">4.32${NB}ms</b>，梯度装进 <b data-v="buckets">4</b>${NB}个桶：<b data-v="sizes">40、32、40、32</b>${NB}MiB</p>`);
    expect(h).toContain(`<p class="clx__row-read" data-hl="comm">通信合计 <b data-v="comm">3.44${NB}ms</b>（这些桶在 64${NB}卡上都是分层最快）</p>`);
    expect(h).toContain(`<p class="clx__row-read" data-hl="exposed">反向结束以后还要等 <b data-v="exposed">798${NB}µs</b></p>`);
    expect([...h.matchAll(/<p class="clx__row-read" data-hl="(\w+)"/g)].map((m) => m[1])).toEqual(['ring', 'rd', 'hier', 'cross', 'bwd', 'comm', 'exposed']);
    expect(h).toContain(`aria-label="64${NB}张卡：消息小于 2.70${NB}MiB 时 recursive doubling 最快，再大分层最快；64${NB}张卡、桶的上限 25${NB}MiB 时 4${NB}个桶，通信合计 3.44${NB}ms，反向结束以后还要等 798${NB}µs"`);
    expect(h).toContain('<div class="clx" data-n="64" data-cap="25">');
    const lo = render(0, 0);
    expect(['ringS', 'rdS', 'hierB', 'cross', 'buckets', 'exposed'].map((k) => v(lo, k))).toEqual([`600${NB}µs`, `26.0${NB}µs`, `12.9${NB}ms`, `1.29${NB}MiB`, '12', `2.06${NB}ms`]);
    expect(lo).toContain('<div class="clx" data-n="16" data-cap="4">');
    const hi = render(6, 4);
    expect(['ringB', 'rdB', 'hierB', 'cross', 'buckets', 'sizes', 'exposed'].map((k) => v(hi, k))).toEqual([`102${NB}ms`, `231${NB}ms`, `21.7${NB}ms`, `23.8${NB}MiB`, '1', '144', `2.51${NB}ms`]);
  });

  it('the explorer starts at 64 GPUs with a 25 MiB cap, with the two slider labels and the note', () => {
    const html = renderToStaticMarkup(<CollectivesExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="all-reduce 的算法和 DDP 的桶：拖动卡数看三种算法的时间怎样变，拖动桶的上限看通信怎样和反向重叠">');
    expect(html).toContain(
      '<p class="clx__note">示意：两级的 α-β 模型，常数是随手取的，不是哪一种硬件的实测。每个节点 8 张卡，每张卡有自己的一条跨节点链路；一条消息在节点内要 2 µs 加上每 MiB 5 µs，跨节点要 20 µs 加上每 MiB 30 µs。ring 是一个串起所有卡的环，每一步都要等跨节点的那一跳；recursive doubling 先在节点内走 3 步、再跨节点走 log₂(N/8) 步，每步交换整条消息；分层先在节点内 reduce-scatter，再让 8 个跨节点的环各 all-reduce 自己那 1/8，最后在节点内 all-gather。右边固定 64 张卡：一个玩具模型的 12 个梯度张量（每层 MLP 16 MiB、attention 8 MiB，共 6 层）按反向里就绪的顺序装桶，整个张量放进去，装到不小于上限就关上，所有桶用同一个上限；反向每 MiB 梯度 30 µs，一个桶的梯度算完就开始 all-reduce，用 64 卡上最快的那种，通信排成一队。读数按这个模型精确算出，取三位有效数字。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['卡数 N', '桶的上限']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['64', `25${NB}MiB`]);
    expect(html).toContain('<div class="clx" data-n="64" data-cap="25">');
    expect(html).not.toContain('<!--');
  });

  it('CL_PARAMS: the GPU and bucket-cap sliders, with every step’s format', () => {
    expect(CL_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(CL_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['n', '卡数 N', 0, 6, 2],
      ['cap', '桶的上限', 0, 4, 2],
    ]);
    expect(CL_NS.map((_, i) => CL_PARAMS[0].format(i))).toEqual(['16', '32', '64', '128', '256', '512', '1024']);
    expect(CL_CAPS.map((_, i) => CL_PARAMS[1].format(i))).toEqual([`4${NB}MiB`, `16${NB}MiB`, `25${NB}MiB`, `64${NB}MiB`, `256${NB}MiB`]);
  });
});
