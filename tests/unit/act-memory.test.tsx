import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ActMemExplorer, { ActMemPlot, AM_PARAMS } from '../../src/components/viz/ActMemExplorer';
import { AM_INIT, AM_SEQS, AM_SHAPE, AM_TERMS, AM_TPS, AMX, amChipX, amFmt, amLayer, amPct, amReadouts, amSegments, amSlots, amTerms, amTotalX, amxX, type AmSeg } from '../../src/lib/act-memory';

const render = (si: number, ti: number, sp = 0, sel = 0, fa = 0) => renderToStaticMarkup(<ActMemPlot si={si} ti={ti} sp={sp} sel={sel} fa={fa} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const NONE = { sp: false, sel: false, fa: false };
const { h, a, L } = AM_SHAPE;
// 每档序列长度一行；每一项是「t、序列并行（s）、不存分数和 softmax（r 是选择性重算或 FlashAttention）后面是五项/每层/占什么都不开的比例/96 层」，数和单位之间的不断行空格写成普通空格
const TABLE = [
  '1:503 MB/126 MB/226 MB/50.3 MB/25.2 MB/931 MB/100%/89.4 GB 1r:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/45.9%/41.1 GB 1s:503 MB/126 MB/226 MB/50.3 MB/25.2 MB/931 MB/100%/89.4 GB 1sr:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/45.9%/41.1 GB 2:252 MB/75.5 MB/126 MB/50.3 MB/25.2 MB/528 MB/56.8%/50.7 GB 2r:0/75.5 MB/126 MB/50.3 MB/25.2 MB/277 MB/29.7%/26.6 GB 2s:252 MB/62.9 MB/113 MB/25.2 MB/12.6 MB/466 MB/50.0%/44.7 GB 2sr:0/62.9 MB/113 MB/25.2 MB/12.6 MB/214 MB/23.0%/20.5 GB 4:126 MB/50.3 MB/75.5 MB/50.3 MB/25.2 MB/327 MB/35.1%/31.4 GB 4r:0/50.3 MB/75.5 MB/50.3 MB/25.2 MB/201 MB/21.6%/19.3 GB 4s:126 MB/31.5 MB/56.6 MB/12.6 MB/6.29 MB/233 MB/25.0%/22.3 GB 4sr:0/31.5 MB/56.6 MB/12.6 MB/6.29 MB/107 MB/11.5%/10.3 GB 8:62.9 MB/37.7 MB/50.3 MB/50.3 MB/25.2 MB/226 MB/24.3%/21.7 GB 8r:0/37.7 MB/50.3 MB/50.3 MB/25.2 MB/164 MB/17.6%/15.7 GB 8s:62.9 MB/15.7 MB/28.3 MB/6.29 MB/3.15 MB/116 MB/12.5%/11.2 GB 8sr:0/15.7 MB/28.3 MB/6.29 MB/3.15 MB/53.5 MB/5.74%/5.13 GB',
  '1:2.01 GB/252 MB/453 MB/101 MB/50.3 MB/2.87 GB/100%/275 GB 1r:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/29.8%/82.1 GB 1s:2.01 GB/252 MB/453 MB/101 MB/50.3 MB/2.87 GB/100%/275 GB 1sr:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/29.8%/82.1 GB 2:1.01 GB/151 MB/252 MB/101 MB/50.3 MB/1.56 GB/54.4%/150 GB 2r:0/151 MB/252 MB/101 MB/50.3 MB/554 MB/19.3%/53.2 GB 2s:1.01 GB/126 MB/226 MB/50.3 MB/25.2 MB/1.43 GB/50.0%/138 GB 2sr:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/14.9%/41.1 GB 4:503 MB/101 MB/151 MB/101 MB/50.3 MB/906 MB/31.6%/87.0 GB 4r:0/101 MB/151 MB/101 MB/50.3 MB/403 MB/14.0%/38.7 GB 4s:503 MB/62.9 MB/113 MB/25.2 MB/12.6 MB/717 MB/25.0%/68.9 GB 4sr:0/62.9 MB/113 MB/25.2 MB/12.6 MB/214 MB/7.46%/20.5 GB 8:252 MB/75.5 MB/101 MB/101 MB/50.3 MB/579 MB/20.2%/55.6 GB 8r:0/75.5 MB/101 MB/101 MB/50.3 MB/327 MB/11.4%/31.4 GB 8s:252 MB/31.5 MB/56.6 MB/12.6 MB/6.29 MB/359 MB/12.5%/34.4 GB 8sr:0/31.5 MB/56.6 MB/12.6 MB/6.29 MB/107 MB/3.73%/10.3 GB',
  '1:8.05 GB/503 MB/906 MB/201 MB/101 MB/9.76 GB/100%/937 GB 1r:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/17.5%/164 GB 1s:8.05 GB/503 MB/906 MB/201 MB/101 MB/9.76 GB/100%/937 GB 1sr:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/17.5%/164 GB 2:4.03 GB/302 MB/503 MB/201 MB/101 MB/5.13 GB/52.6%/493 GB 2r:0/302 MB/503 MB/201 MB/101 MB/1.11 GB/11.3%/106 GB 2s:4.03 GB/252 MB/453 MB/101 MB/50.3 MB/4.88 GB/50.0%/469 GB 2sr:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/8.76%/82.1 GB 4:2.01 GB/201 MB/302 MB/201 MB/101 MB/2.82 GB/28.9%/271 GB 4r:0/201 MB/302 MB/201 MB/101 MB/805 MB/8.25%/77.3 GB 4s:2.01 GB/126 MB/226 MB/50.3 MB/25.2 MB/2.44 GB/25.0%/234 GB 4sr:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/4.38%/41.1 GB 8:1.01 GB/151 MB/201 MB/201 MB/101 MB/1.66 GB/17.0%/159 GB 8r:0/151 MB/201 MB/201 MB/101 MB/654 MB/6.70%/62.8 GB 8s:1.01 GB/62.9 MB/113 MB/25.2 MB/12.6 MB/1.22 GB/12.5%/117 GB 8sr:0/62.9 MB/113 MB/25.2 MB/12.6 MB/214 MB/2.19%/20.5 GB',
  '1:32.2 GB/1.01 GB/1.81 GB/403 MB/201 MB/35.6 GB/100%/3.42 TB 1r:0/1.01 GB/1.81 GB/403 MB/201 MB/3.42 GB/9.60%/329 GB 1s:32.2 GB/1.01 GB/1.81 GB/403 MB/201 MB/35.6 GB/100%/3.42 TB 1sr:0/1.01 GB/1.81 GB/403 MB/201 MB/3.42 GB/9.60%/329 GB 2:16.1 GB/604 MB/1.01 GB/403 MB/201 MB/18.3 GB/51.4%/1.76 TB 2r:0/604 MB/1.01 GB/403 MB/201 MB/2.21 GB/6.21%/213 GB 2s:16.1 GB/503 MB/906 MB/201 MB/101 MB/17.8 GB/50.0%/1.71 TB 2sr:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/4.80%/164 GB 4:8.05 GB/403 MB/604 MB/403 MB/201 MB/9.66 GB/27.1%/928 GB 4r:0/403 MB/604 MB/403 MB/201 MB/1.61 GB/4.52%/155 GB 4s:8.05 GB/252 MB/453 MB/101 MB/50.3 MB/8.91 GB/25.0%/855 GB 4sr:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/2.40%/82.1 GB 8:4.03 GB/302 MB/403 MB/403 MB/201 MB/5.34 GB/15.0%/512 GB 8r:0/302 MB/403 MB/403 MB/201 MB/1.31 GB/3.67%/126 GB 8s:4.03 GB/126 MB/226 MB/50.3 MB/25.2 MB/4.45 GB/12.5%/428 GB 8sr:0/126 MB/226 MB/50.3 MB/25.2 MB/428 MB/1.20%/41.1 GB',
  '1:129 GB/2.01 GB/3.62 GB/805 MB/403 MB/136 GB/100%/13.0 TB 1r:0/2.01 GB/3.62 GB/805 MB/403 MB/6.85 GB/5.04%/657 GB 1s:129 GB/2.01 GB/3.62 GB/805 MB/403 MB/136 GB/100%/13.0 TB 1sr:0/2.01 GB/3.62 GB/805 MB/403 MB/6.85 GB/5.04%/657 GB 2:64.4 GB/1.21 GB/2.01 GB/805 MB/403 MB/68.9 GB/50.7%/6.61 TB 2r:0/1.21 GB/2.01 GB/805 MB/403 MB/4.43 GB/3.26%/425 GB 2s:64.4 GB/1.01 GB/1.81 GB/403 MB/201 MB/67.8 GB/50.0%/6.51 TB 2sr:0/1.01 GB/1.81 GB/403 MB/201 MB/3.42 GB/2.52%/329 GB 4:32.2 GB/805 MB/1.21 GB/805 MB/403 MB/35.4 GB/26.1%/3.40 TB 4r:0/805 MB/1.21 GB/805 MB/403 MB/3.22 GB/2.37%/309 GB 4s:32.2 GB/503 MB/906 MB/201 MB/101 MB/33.9 GB/25.0%/3.26 TB 4sr:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/1.26%/164 GB 8:16.1 GB/604 MB/805 MB/805 MB/403 MB/18.7 GB/13.8%/1.80 TB 8r:0/604 MB/805 MB/805 MB/403 MB/2.62 GB/1.93%/251 GB 8s:16.1 GB/252 MB/453 MB/101 MB/50.3 MB/17.0 GB/12.5%/1.63 TB 8sr:0/252 MB/453 MB/101 MB/50.3 MB/856 MB/0.631%/82.1 GB',
  '1:515 GB/4.03 GB/7.25 GB/1.61 GB/805 MB/529 GB/100%/50.8 TB 1r:0/4.03 GB/7.25 GB/1.61 GB/805 MB/13.7 GB/2.59%/1.31 TB 1s:515 GB/4.03 GB/7.25 GB/1.61 GB/805 MB/529 GB/100%/50.8 TB 1sr:0/4.03 GB/7.25 GB/1.61 GB/805 MB/13.7 GB/2.59%/1.31 TB 2:258 GB/2.42 GB/4.03 GB/1.61 GB/805 MB/267 GB/50.4%/25.6 TB 2r:0/2.42 GB/4.03 GB/1.61 GB/805 MB/8.86 GB/1.67%/850 GB 2s:258 GB/2.01 GB/3.62 GB/805 MB/403 MB/265 GB/50.0%/25.4 TB 2sr:0/2.01 GB/3.62 GB/805 MB/403 MB/6.85 GB/1.29%/657 GB 4:129 GB/1.61 GB/2.42 GB/1.61 GB/805 MB/135 GB/25.6%/13.0 TB 4r:0/1.61 GB/2.42 GB/1.61 GB/805 MB/6.44 GB/1.22%/618 GB 4s:129 GB/1.01 GB/1.81 GB/403 MB/201 MB/132 GB/25.0%/12.7 TB 4sr:0/1.01 GB/1.81 GB/403 MB/201 MB/3.42 GB/0.647%/329 GB 8:64.4 GB/1.21 GB/1.61 GB/1.61 GB/805 MB/69.7 GB/13.2%/6.69 TB 8r:0/1.21 GB/1.61 GB/1.61 GB/805 MB/5.23 GB/0.989%/503 GB 8s:64.4 GB/503 MB/906 MB/201 MB/101 MB/66.1 GB/12.5%/6.35 TB 8sr:0/503 MB/906 MB/201 MB/101 MB/1.71 GB/0.323%/164 GB',
];
const line = (si: number) =>
  AM_TPS.flatMap((t, ti) =>
    [0, 1].flatMap((sp) =>
      [0, 1].map((rm) => {
        const r = amReadouts(si, ti, sp, rm, 0);
        return `${t}${sp ? 's' : ''}${rm ? 'r' : ''}:${[r.score, r.attn, r.mlp, r.ln, r.mask, r.layer, r.ratio, r.model].join('/')}`.replaceAll('\u00a0', ' ');
      }),
    ),
  ).join(' ');
const GB = (x: number) => Number((x / 1e9).toFixed(3));

describe('the activations of one layer (2205.05198 v1 §4.1, GPT-3 175B)', () => {
  it('the settings and the sliders’ start: s = 2048, t = 8, the three switches off', () => {
    expect(AM_SEQS).toEqual([1024, 2048, 4096, 8192, 16384, 32768]);
    expect(AM_TPS).toEqual([1, 2, 4, 8]);
    expect(AM_SHAPE).toEqual({ h: 12288, a: 96, L: 96, b: 1 });
    expect(AM_INIT).toEqual({ s: 1, t: 3, sp: 0, sel: 0, fa: 0 });
    expect(AM_TERMS).toEqual(['score', 'attn', 'mlp', 'ln', 'mask']);
  });

  it('the five terms add up to the six rows of table 2, at every s and t', () => {
    for (const s of [...AM_SEQS, 1000, 3000])
      for (const t of [...AM_TPS, 3, 16]) {
        const sbh = s * h;
        const r = (sp: boolean, sel: boolean, fa = false) => amLayer(s, t, { sp, sel, fa });
        // 都是整数或整数除以 t，t 是 2 的幂时精确；3、16 和 1000、3000 有舍入，12 位够（实测最多差 1 ulp）
        const close = (x: number, y: number) => expect(Math.abs(x - y) / y).toBeLessThan(1e-12);
        close(r(false, false), t === 1 ? sbh * (34 + (5 * a * s) / h) : sbh * (10 + 24 / t + (5 * a * s) / (h * t))); // 式 1、式 2
        close(r(true, false), (sbh / t) * (34 + (5 * a * s) / h)); // 式 4
        close(r(false, true), sbh * (10 + 24 / t)); // 张量并行加选择性重算
        close(r(true, true), (34 * sbh) / t); // 再加序列并行
        // FlashAttention 和选择性重算去掉的是同一项，两个都开也只去掉一次
        expect(r(false, false, true)).toBe(r(false, true));
        expect(r(true, true, true)).toBe(r(true, true));
        expect(amTerms(s, t, { sp: false, sel: true, fa: true })).toEqual(amTerms(s, t, { sp: false, sel: true, fa: false }));
        expect(amTerms(s, t, NONE).score).toBe((5 * a * s * s) / t);
      }
    // 逐项：五段加起来是 34 和 5as²b；只开张量并行时不除以 t 的是 LayerNorm 4、dropout 的 mask 2、QKV 和第一个线性层的输入各 2，共 10
    const x = amTerms(2048, 1, NONE);
    const sbh = 2048 * h;
    expect([x.attn / sbh, x.mlp / sbh, x.ln / sbh, x.mask / sbh, x.score / (a * 2048 * 2048)]).toEqual([10, 18, 4, 2, 5]);
    const y = amTerms(2048, 8, NONE);
    expect([y.attn / sbh, y.mlp / sbh, y.ln / sbh, y.mask / sbh, (y.score * 8) / (a * 2048 * 2048)]).toEqual([3, 4, 4, 2, 5]);
    const z = amTerms(2048, 8, { sp: true, sel: false, fa: false });
    expect([z.attn, z.mlp, z.ln, z.mask].map((u) => (u * 8) / sbh)).toEqual([10, 18, 4, 2]);
    // t = 1 时序列并行开不开都一样
    for (const s of AM_SEQS) expect(amTerms(s, 1, { sp: true, sel: false, fa: false })).toEqual(amTerms(s, 1, NONE));
  });

  it('the GPT-3 numbers of facts-act: 0.856, 2.013, 2.869, 0.579, 0.359, 0.327, 0.107 GB a layer, and 5as/h = 80', () => {
    const s = 2048;
    expect((5 * a * s) / h).toBe(80);
    expect(GB(34 * s * h)).toBe(0.856);
    expect(GB(amTerms(s, 1, NONE).score)).toBe(2.013);
    expect([NONE, { sp: true, sel: false, fa: false }].map((o) => GB(amLayer(s, 1, o)))).toEqual([2.869, 2.869]);
    expect([
      [false, false],
      [true, false],
      [false, true],
      [true, true],
    ].map(([sp, sel]) => GB(amLayer(s, 8, { sp, sel, fa: false })))).toEqual([0.579, 0.359, 0.327, 0.107]);
    // 96 层：275.4、55.6、34.4、31.4、10.27 GB；t = 1 时选择性重算省下 80/114 = 70.2%（t = 8、只开张量并行时是 10/23 = 43.5%）
    expect([amLayer(s, 1, NONE), amLayer(s, 8, NONE), amLayer(s, 8, { sp: true, sel: false, fa: false }), amLayer(s, 8, { sp: false, sel: true, fa: false }), amLayer(s, 8, { sp: true, sel: true, fa: false })].map((x) => Number(((L * x) / 1e9).toFixed(2)))).toEqual([275.41, 55.57, 34.43, 31.41, 10.27]);
    expect(Number((1 - amLayer(s, 1, { sp: false, sel: true, fa: false }) / amLayer(s, 1, NONE)).toFixed(3))).toBe(0.702);
  });

  it('the guards of the model and the formats, on both sides', () => {
    for (const bad of [0, -1, 1.5, NaN, Infinity, true as unknown as number]) {
      expect(() => amTerms(bad, 1, NONE)).toThrow(`the sequence length must be a positive integer, got ${bad}`);
      expect(() => amTerms(2048, bad, NONE)).toThrow(`the tensor-parallel degree must be a positive integer, got ${bad}`);
      expect(() => amLayer(bad, 1, NONE)).toThrow(`the sequence length must be a positive integer, got ${bad}`);
    }
    for (const bad of [{ sp: 1, sel: false, fa: false }, { sp: false, sel: 0, fa: false }, { sp: false, sel: false, fa: 'yes' }])
      expect(() => amTerms(2048, 8, bad as unknown as typeof NONE)).toThrow(`the switches sp, sel, fa must be true or false, got ${bad.sp}, ${bad.sel}, ${bad.fa}`);
    expect(amTerms(1, 1, NONE)).toEqual({ score: 480, attn: 122880, mlp: 221184, ln: 49152, mask: 24576 });
    // 进位到 1000 时换下一个单位；TB 没有下一个，999.5 TB 起不收
    expect([0, 1e6, 999.4e6, 999.6e6, 1e9, 2.868903936e9, 999.6e9, 50792283242496, 999.4e12].map(amFmt)).toEqual(['0', '1.00\u00a0MB', '999\u00a0MB', '1.00\u00a0GB', '1.00\u00a0GB', '2.87\u00a0GB', '1.00\u00a0TB', '50.8\u00a0TB', '999\u00a0TB']);
    for (const bad of [999999, 999.5e12, 1e15, -1, NaN, Infinity]) expect(() => amFmt(bad)).toThrow(`bytes are 0 or in [1e6, 999.5e12), got ${bad}`);
    // 比例收 [10⁻⁸, 1]：再小 toPrecision(3) 就写成指数（9e-9 是 9.00e-7%）
    expect([1, 0.5, 0.2016, 0.00323, 0.0574, 1e-8].map(amPct)).toEqual(['100%', '50.0%', '20.2%', '0.323%', '5.74%', '0.00000100%']);
    for (const bad of [0, 9e-9, 1.0001, -0.5, NaN]) expect(() => amPct(bad)).toThrow(`a ratio in [1e-8, 1], got ${bad}`);
  });

  it('the readouts at every setting, none near a rounding midpoint', () => {
    for (let si = 0; si < AM_SEQS.length; si++) expect(line(si)).toBe(TABLE[si]);
    // 选择性重算、FlashAttention、两个都开，读数都一样
    for (let si = 0; si < 6; si++)
      for (let ti = 0; ti < 4; ti++)
        for (const sp of [0, 1]) {
          const r = amReadouts(si, ti, sp, 1, 0);
          expect(amReadouts(si, ti, sp, 0, 1)).toEqual(r);
          expect(amReadouts(si, ti, sp, 1, 1)).toEqual(r);
          // 「什么都不开」的七个读数只随 s 变：每种设定都和 t = 1、三个开关都关时的当前读数一样
          const b = amReadouts(si, 0, 0, 0, 0);
          for (const q of [r, amReadouts(si, ti, sp, 0, 0)]) {
            expect([q.s, q.t]).toEqual([String(AM_SEQS[si]), String(AM_TPS[ti])]);
            expect([q.score0, q.attn0, q.mlp0, q.ln0, q.mask0, q.layer0, q.model0]).toEqual([b.score, b.attn, b.mlp, b.ln, b.mask, b.layer, b.model]);
          }
        }
    expect(amReadouts(1, 3, 0, 0, 0)).toEqual({
      s: '2048',
      t: '8',
      score: '252\u00a0MB',
      attn: '75.5\u00a0MB',
      mlp: '101\u00a0MB',
      ln: '101\u00a0MB',
      mask: '50.3\u00a0MB',
      score0: '2.01\u00a0GB',
      attn0: '252\u00a0MB',
      mlp0: '453\u00a0MB',
      ln0: '101\u00a0MB',
      mask0: '50.3\u00a0MB',
      layer: '579\u00a0MB',
      layer0: '2.87\u00a0GB',
      ratio: '20.2%',
      model: '55.6\u00a0GB',
      model0: '275\u00a0GB',
    });
    for (const bad of [-1, 6, 0.5, NaN]) expect(() => amReadouts(bad, 3, 0, 0, 0)).toThrow(`the sequence switch is an integer in [0, 5], got ${bad}`);
    for (const bad of [-1, 4, 0.5, NaN]) expect(() => amReadouts(1, bad, 0, 0, 0)).toThrow(`the TP switch is an integer in [0, 3], got ${bad}`);
    for (const bad of [2, -1, 0.5, NaN]) {
      expect(() => amReadouts(1, 3, bad, 0, 0)).toThrow(`the switches are 0 or 1, got ${bad}, 0, 0`);
      expect(() => amReadouts(1, 3, 0, bad, 0)).toThrow(`the switches are 0 or 1, got 0, ${bad}, 0`);
      expect(() => amReadouts(1, 3, 0, 0, bad)).toThrow(`the switches are 0 or 1, got 0, 0, ${bad}`);
    }
    // 三位有效数字：每个字节数（精确的整数，除以 10⁶、10⁹ 或 10¹² 只舍入一次）和比例离进位的中点都在末位的 0.002 以外；
    // 最近的是 s = 2048、t = 2、选择性重算时 96 层的 53150220288 字节，53.150220288 GB 差末位的 0.0022
    let worst = 1;
    let at = '';
    for (const s of AM_SEQS)
      for (const t of AM_TPS)
        for (const sp of [false, true])
          for (const sel of [false, true]) {
            const o = { sp, sel, fa: false };
            const x = amTerms(s, t, o);
            const layer = amLayer(s, t, o);
            for (const [k, y] of [...AM_TERMS.map((k) => [k, x[k]] as const), ['layer', layer] as const, ['model', L * layer] as const, ['ratio', (100 * layer) / amLayer(s, 1, NONE)] as const]) {
              if (y === 0) continue;
              const f = ((y / 10 ** Math.floor(Math.log10(y))) * 100) % 1;
              if (Math.abs(f - 0.5) < worst) [worst, at] = [Math.abs(f - 0.5), `${s} ${t} ${sp} ${sel} ${k}`];
            }
          }
    expect(worst).toBeGreaterThan(0.002);
    // 准确值是 0.00220288（53150220288 字节取三位有效数字时，531.50220288 离中点 531.5 的距离）；这里的 worst 经过一次除法和取余，差的只是浮点的舍入（实测 8.7 × 10⁻¹⁴）
    expect(Math.abs(worst - 0.00220288)).toBeLessThan(1e-9);
    expect(at).toBe('2048 2 false true model');
  });
});

describe('ActMemPlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect([0, 0.25, 0.5, 0.75, 1].map(amxX)).toEqual([66, 126, 186, 246, 306]);
    for (const bad of [-0.01, 1.01, NaN]) expect(() => amxX(bad)).toThrow(`a fraction in [0, 1], got ${bad}`);
    expect(AMX).toEqual({ W: 400, H: 140, TITLE_Y: 14, LABEL_X: 60, X0: 66, BW: 240, BAR_H: 16, Y_BASE: 22, Y_NOW: 46, AXIS_Y: 70, TICK_Y: 81, NAME_Y: 94, LEGEND_Y: 114, LEGEND_Y2: 130, GAP: 4, MINW: 8, CHIP_W: 6, CHIP_H: 10 });
    // 小格里的色块在格子正中，比格子窄、比条矮
    expect([AMX.CHIP_W < AMX.MINW, AMX.CHIP_H < AMX.BAR_H]).toEqual([true, true]);
    // 「什么都不开」（10px，5 个字）右对齐在 60，左端在 10；两根条隔 8，轴在第二根条下面 8；刻度的字（9px，基线以上约 0.8em）在 3 长的刻度线下面，轴的名字比刻度低 13
    expect(AMX.LABEL_X - 5 * 10).toBeGreaterThanOrEqual(4);
    expect(AMX.Y_NOW - (AMX.Y_BASE + AMX.BAR_H)).toBe(8);
    expect(AMX.AXIS_Y - (AMX.Y_NOW + AMX.BAR_H)).toBe(8);
    expect(AMX.TICK_Y - 0.8 * 9).toBeGreaterThan(AMX.AXIS_Y + 3);
    expect(AMX.NAME_Y - AMX.TICK_Y).toBeGreaterThanOrEqual(12);
    expect(AMX.LEGEND_Y - AMX.NAME_Y).toBeGreaterThanOrEqual(16);
    expect(AMX.LEGEND_Y2 - AMX.LEGEND_Y).toBeGreaterThanOrEqual(14);
    expect(AMX.LEGEND_Y2 + 2.7 + 2).toBeLessThanOrEqual(AMX.H);
    // 标题在第一根条上面：字框（10px）的下沿离条还有 4 以上
    expect(AMX.TITLE_Y + 2.7 + 4).toBeLessThanOrEqual(AMX.Y_BASE);
  });

  it('the segments run left to right in the order of AM_TERMS, zero terms dropped; each takes the pointer over its own extent and has an 8-wide slot right of the bar', () => {
    const scale = amLayer(2048, 1, NONE);
    const str = (gs: readonly AmSeg[]) => gs.map((g) => `${g.key}@${g.x}+${g.w}`);
    expect(amSegments(amTerms(2048, 1, NONE), scale)).toEqual([
      { key: 'score', x: 66, w: 168.42 },
      { key: 'attn', x: 234.42, w: 21.05 },
      { key: 'mlp', x: 255.47, w: 37.9 },
      { key: 'ln', x: 293.37, w: 8.42 },
      { key: 'mask', x: 301.79, w: 4.21 },
    ]);
    // 小格从条的右端（306）空 4 起，每段一格、每格 8 宽
    expect(str(amSlots(amSegments(amTerms(2048, 1, NONE), scale)))).toEqual(['score@310+8', 'attn@318+8', 'mlp@326+8', 'ln@334+8', 'mask@342+8']);
    // 表 2 的 359 MB 那一行（s = 2048、t = 8、开序列并行）：MLP 那一段只有 4.74 宽，夹在 attention（2.63）和 LayerNorm（1.05）中间；接指针的是它自己那一段和它的小格
    const sp8 = amSegments(amTerms(2048, 8, { sp: true, sel: false, fa: false }), scale);
    expect(str(sp8)).toEqual(['score@66+21.05', 'attn@87.05+2.63', 'mlp@89.68+4.74', 'ln@94.42+1.05', 'mask@95.47+0.53']);
    expect(str(amSlots(sp8))).toEqual(['score@100+8', 'attn@108+8', 'mlp@116+8', 'ln@124+8', 'mask@132+8']);
    const s5 = amLayer(32768, 1, NONE);
    const both = amSegments(amTerms(32768, 8, { sp: true, sel: true, fa: false }), s5);
    expect(both.map((g) => g.key)).toEqual(['attn', 'mlp', 'ln', 'mask']);
    expect(str(amSlots(both))).toEqual(['attn@70.78+8', 'mlp@78.78+8', 'ln@86.78+8', 'mask@94.78+8']);
    expect(amSlots([])).toEqual([]);
    expect([amChipX({ key: 'mask', x: 342, w: 8 }), amChipX({ key: 'attn', x: 70.78, w: 8 })]).toEqual([343, 71.78]);
    for (const bad of [0, -1, Infinity, NaN]) expect(() => amSegments(amTerms(2048, 1, NONE), bad)).toThrow(`the scale must be a positive finite number, got ${bad}`);
    expect(() => amSegments(amTerms(2048, 1, NONE), scale / 2)).toThrow(`a fraction in [0, 1], got ${amTerms(2048, 1, NONE).score / (scale / 2)}`);
    // 合计写在最后一个小格右边 4；「什么都不开」那根最靠右，写到 354，按每个字 6 宽算到 396，还在画板里
    expect(amTotalX(amSlots(amSegments(amTerms(2048, 1, NONE), scale)))).toBe(354);
    expect(amTotalX([{ key: 'mask', x: 115.89, w: 8 }])).toBe(127.89);
    expect(() => amTotalX([])).toThrow('a bar has at least one segment, got 0');
    let right = 0;
    let widest = 0;
    let narrowest = Infinity;
    let drift = 0;
    for (const [si, s] of AM_SEQS.entries())
      for (const [ti, t] of AM_TPS.entries())
        for (const [sp, sel, fa] of [0, 1, 2, 3, 4, 5, 6, 7].map((m) => [m & 1, (m >> 1) & 1, m >> 2])) {
          const sc = amLayer(s, 1, NONE);
          const rd = amReadouts(si, ti, sp, sel, fa);
          for (const [tm, total] of [
            [amTerms(s, 1, NONE), rd.layer0],
            [amTerms(s, t, { sp: sp === 1, sel: sel === 1, fa: fa === 1 }), rd.layer],
          ] as const) {
            const segs = amSegments(tm, sc);
            const slots = amSlots(segs);
            expect(segs.map((g) => g.key)).toEqual(AM_TERMS.filter((k) => tm[k] > 0));
            const last = segs[segs.length - 1];
            const end = Number((last.x + last.w).toFixed(2));
            // 条的右端就是这一层占「什么都不开」那一层的比例；两边都是取到两位小数的数，只差浮点加法的舍入
            drift = Math.max(drift, Math.abs(last.x + last.w - amxX(AM_TERMS.reduce((u, k) => u + tm[k], 0) / sc)));
            segs.forEach((g, i) => {
              // 看得见的段一段接一段，从 X0 到条的右端，每段都有宽度
              expect(g.x).toBe(i === 0 ? AMX.X0 : Number((segs[i - 1].x + segs[i - 1].w).toFixed(2)));
              expect(g.w).toBeGreaterThan(0);
              narrowest = Math.min(narrowest, g.w);
              // 第 i 段的小格是从条的右端空 GAP 起的第 i 格，MINW 宽
              expect(slots[i]).toEqual({ key: g.key, x: Number((end + AMX.GAP + i * AMX.MINW).toFixed(2)), w: AMX.MINW });
            });
            widest = Math.max(widest, slots[slots.length - 1].x + AMX.MINW);
            expect(amTotalX(slots)).toBe(Number((slots[slots.length - 1].x + AMX.MINW + 4).toFixed(2)));
            right = Math.max(right, amTotalX(slots) + 6 * total.length);
          }
        }
    // 实测最多差 2.8 × 10⁻¹⁴；1e-9 远小于坐标的最小单位 0.01
    expect(drift).toBeLessThan(1e-9);
    // 最窄的一段（s = 32768、t = 8、开序列并行和选择性重算时 dropout 的 mask）只有 0.05 宽，靠它的小格接指针
    expect(narrowest).toBe(0.05);
    expect(right).toBe(396);
    expect(right).toBeLessThanOrEqual(AMX.W - 4);
    // 小格最多伸到 350（「什么都不开」那根，五格），还在画板里
    expect(widest).toBe(350);
    expect(widest).toBeLessThanOrEqual(AMX.W - 4);
  });

  it('each term is one group with its segments, chips, hits and slots, drawn as score, attn, mlp, ln, mask; no two hits overlap, each segment lies in its own hit, every key has an 8-wide target, all on the board', () => {
    for (let si = 0; si < 6; si++)
      for (let ti = 0; ti < 4; ti++)
        for (const [sp, sel, fa] of [0, 1, 2, 3, 4, 5, 6, 7].map((m) => [m & 1, (m >> 1) & 1, m >> 2])) {
          const s = AM_SEQS[si];
          const t = AM_TPS[ti];
          const sc = amLayer(s, 1, NONE);
          const base = amSegments(amTerms(s, 1, NONE), sc);
          const now = amSegments(amTerms(s, t, { sp: sp === 1, sel: sel === 1, fa: fa === 1 }), sc);
          const [sb, sn] = [amSlots(base), amSlots(now)];
          const rect = (cls: string, g: { x: number; w: number }, y: number) => `<rect class="${cls}" x="${g.x}" y="${y}" width="${g.w}" height="16"></rect>`;
          // 色块：在小格正中，6 宽、10 高，比条低 3
          const chip = (k: string, g: AmSeg, y: number) => `<rect class="amx__chip amx__seg--${k}" x="${amChipX(g)}" y="${y + 3}" width="6" height="10"></rect>`;
          const groups = AM_TERMS.map((k) => {
            const on = (gs: readonly AmSeg[]) => gs.filter((g) => g.key === k);
            const vis = [...on(base).map((g) => rect(`amx__seg amx__seg--${k}`, g, 22)), ...on(now).map((g) => rect(`amx__seg amx__seg--${k}`, g, 46))];
            const chips = [...on(sb).map((g) => chip(k, g, 22)), ...on(sn).map((g) => chip(k, g, 46))];
            const hit = [...on(base).map((g) => rect('amx__hit', g, 22)), ...on(now).map((g) => rect('amx__hit', g, 46))];
            const slot = [...on(sb).map((g) => rect('amx__slot', g, 22)), ...on(sn).map((g) => rect('amx__slot', g, 46))];
            return `<g class="amx__set amx__set--${k}" data-hl="${k}">${vis.join('')}${chips.join('')}${hit.join('')}${slot.join('')}</g>`;
          }).join('');
          const html = render(si, ti, sp, sel, fa);
          const rd = amReadouts(si, ti, sp, sel, fa);
          const tag = `${s} ${t} ${sp}${sel}${fa}`;
          expect(html, tag).toContain(`当前设置</text>${groups}<text class="amx__total" x="${amTotalX(sb)}" y="34">${rd.layer0}</text><text class="amx__total" x="${amTotalX(sn)}" y="58">${rd.layer}</text><line class="amx__axis"`);
          // 从画出来的矩形核对：不同的两块接指针的矩形不重叠（只在边上相接；坐标都是两位小数，1e-9 只容浮点加法的舍入），
          // 每一段看得见的部分都在它自己那一项的一块里，每一项在每根条上都有一块不窄于 8 的，都在画板里
          const drawn = [...html.matchAll(/<g class="amx__set amx__set--(\w+)" data-hl="\w+">(.*?)<\/g>/g)].flatMap(([, k, inner]) =>
            [...inner.matchAll(/<rect class="([^"]+)" x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)">/g)].map((m) => ({ k, cls: m[1], x: +m[2], y: +m[3], w: +m[4], h: +m[5] })),
          );
          const hits = drawn.filter((r) => r.cls === 'amx__hit' || r.cls === 'amx__slot');
          expect(hits.length, tag).toBe(2 * (base.length + now.length));
          for (const [i, p] of hits.entries())
            for (const q of hits.slice(i + 1)) expect(p.x + p.w <= q.x + 1e-9 || q.x + q.w <= p.x + 1e-9 || p.y + p.h <= q.y || q.y + q.h <= p.y, `${tag} ${p.k} ${q.k}`).toBe(true);
          for (const g of drawn.filter((r) => r.cls.startsWith('amx__seg ')))
            expect(hits.some((r) => r.k === g.k && r.cls === 'amx__hit' && r.x <= g.x && g.x + g.w <= r.x + r.w + 1e-9 && r.y <= g.y && g.y + g.h <= r.y + r.h), `${tag} ${g.k}`).toBe(true);
          for (const [segs, y] of [
            [base, 22],
            [now, 46],
          ] as const)
            for (const g of segs) expect(hits.some((r) => r.k === g.key && r.y === y && r.w >= AMX.MINW), `${tag} ${g.key} ${y}`).toBe(true);
          for (const r of hits) expect(r.x >= 0 && r.x + r.w <= AMX.W && r.y >= 0 && r.y + r.h <= AMX.H, `${tag} ${r.k}`).toBe(true);
          // 色块在它自己的小格里
          for (const c of drawn.filter((r) => r.cls.startsWith('amx__chip ')))
            expect(hits.some((r) => r.k === c.k && r.cls === 'amx__slot' && r.x < c.x && c.x + c.w < r.x + r.w && r.y < c.y && c.y + c.h < r.y + r.h), `${tag} ${c.k}`).toBe(true);
          // 外框的 data-、读屏说明和十四个读数，每种设定都按 amReadouts 核对
          const sw = (x: number) => (x ? '开' : '关');
          expect(html, tag).toContain(`<div class="amx" data-s="${s}" data-t="${t}" data-sp="${sp}" data-sel="${sel}" data-fa="${fa}">`);
          expect(html, tag).toContain(`aria-label="序列长度 ${s}、张量并行 ${t}，序列并行${sw(sp)}、选择性重算${sw(sel)}、FlashAttention ${sw(fa)}：每层 ${rd.layer}，是什么都不开的 ${rd.ratio}；96\u00a0层 ${rd.model}"`);
          const KEYS = ['score', 'attn', 'mlp', 'ln', 'mask', 'score0', 'attn0', 'mlp0', 'ln0', 'mask0', 'layer', 'ratio', 'model', 'model0'] as const;
          expect(KEYS.map((k) => v(html, k)), tag).toEqual(KEYS.map((k) => rd[k]));
        }
    // 默认（s = 2048、t = 8）时下面那根条的分数和 softmax 只剩 1/8；合计写在最后一个小格右端加 4：上面 350 + 4，下面 158.42 + 4
    const h0 = render(1, 3);
    expect(h0).toContain('<rect class="amx__seg amx__seg--score" x="66" y="46" width="21.05" height="16"></rect>');
    expect(h0).toContain('<rect class="amx__chip amx__seg--mask" x="151.42" y="49" width="6" height="10"></rect>');
    expect(h0).toContain('<rect class="amx__slot" x="150.42" y="46" width="8" height="16"></rect>');
    expect(h0).toContain('<text class="amx__total" x="354" y="34">2.87\u00a0GB</text><text class="amx__total" x="162.42" y="58">579\u00a0MB</text>');
    expect(count(render(1, 3, 0, 1, 0), /amx__seg--score/g)).toBe(1 + 1 + 1); // 「什么都不开」那根的段和它的色块、图例，下面那根没有
  });

  it('the bar labels, the axis, the ticks, the title and the legend in two rows', () => {
    const h0 = render(1, 3);
    expect(h0).toContain('<text class="amx__title" x="4" y="14">一层存下的激活（GPT-3 175B 的形状，micro-batch 为 1）</text><text class="amx__label" x="60" y="34" text-anchor="end">什么都不开</text><text class="amx__label" x="60" y="58" text-anchor="end">当前设置</text>');
    expect(h0).toContain('<line class="amx__axis" x1="66" y1="70" x2="306" y2="70"></line>');
    expect([...h0.matchAll(/<line class="amx__axis" x1="([^"]+)" y1="70" x2="[^"]+" y2="73"><\/line><text class="amx__tick" x="[^"]+" y="81" text-anchor="middle">([^<]*)</g)].map((m) => `${m[2]}@${m[1]}`)).toEqual(['0@66', '25%@126', '50%@186', '75%@246', '100%@306']);
    expect(h0).toContain('<text class="amx__tick" x="186" y="94" text-anchor="middle">占「什么都不开」那一层的比例</text>');
    expect(h0).toContain(
      '<g class="amx__key"><g class="amx__pair amx__pair--score"><rect class="amx__swatch amx__seg amx__seg--score" x="4" y="106" width="10" height="8"></rect><text class="amx__name" x="18" y="114">分数和 softmax</text></g><g class="amx__pair amx__pair--attn"><rect class="amx__swatch amx__seg amx__seg--attn" x="104" y="106" width="10" height="8"></rect><text class="amx__name" x="118" y="114">attention 的线性部分</text></g><g class="amx__pair amx__pair--mlp"><rect class="amx__swatch amx__seg amx__seg--mlp" x="236" y="106" width="10" height="8"></rect><text class="amx__name" x="250" y="114">MLP</text></g><g class="amx__pair amx__pair--ln"><rect class="amx__swatch amx__seg amx__seg--ln" x="4" y="122" width="10" height="8"></rect><text class="amx__name" x="18" y="130">LayerNorm</text></g><g class="amx__pair amx__pair--mask"><rect class="amx__swatch amx__seg amx__seg--mask" x="86" y="122" width="10" height="8"></rect><text class="amx__name" x="100" y="130">dropout 的 mask</text></g></g>',
    );
    for (const [si, ti, sp, sel, fa] of [
      [1, 3, 0, 0, 0],
      [0, 0, 0, 0, 0],
      [5, 3, 1, 1, 1],
    ]) {
      const r = render(si, ti, sp, sel, fa);
      for (const key of AM_TERMS) expect(count(r, new RegExp(`data-hl="${key}"`, 'g'))).toBe(2);
      expect(count(r, /data-hl=/g)).toBe(10);
      expect(count(r, /class="amx__hit"/g)).toBe(sel || fa ? 9 : 10);
      expect(count(r, /class="amx__slot"/g)).toBe(sel || fa ? 9 : 10);
      expect(count(r, /class="amx__chip amx__seg--/g)).toBe(sel || fa ? 9 : 10);
      expect(count(r, /class="amx__seg /g)).toBe(sel || fa ? 9 : 10);
      expect(count(r, /class="amx__swatch amx__seg amx__seg--/g)).toBe(5);
      expect(count(r, /<text /g)).toBe(1 + 2 + 2 + 5 + 1 + 5);
      expect(r).not.toContain('<!--');
    }
  });

  it('the readout rows carry their keys and the numbers, and the aria-label says the same', () => {
    const h0 = render(1, 3);
    const KEYS = ['score', 'attn', 'mlp', 'ln', 'mask', 'score0', 'attn0', 'mlp0', 'ln0', 'mask0', 'layer', 'ratio', 'model', 'model0'];
    expect(KEYS.map((k) => v(h0, k))).toEqual(['252\u00a0MB', '75.5\u00a0MB', '101\u00a0MB', '101\u00a0MB', '50.3\u00a0MB', '2.01\u00a0GB', '252\u00a0MB', '453\u00a0MB', '101\u00a0MB', '50.3\u00a0MB', '579\u00a0MB', '20.2%', '55.6\u00a0GB', '275\u00a0GB']);
    expect(h0).toContain('<p class="amx__row-read" data-hl="score">分数和 softmax（5as²b）：<b data-v="score">252\u00a0MB</b>，什么都不开时 <b data-v="score0">2.01\u00a0GB</b></p>');
    expect(h0).toContain('<p class="amx__row-read" data-hl="attn">attention 的线性部分（10sbh）：<b data-v="attn">75.5\u00a0MB</b>，什么都不开时 <b data-v="attn0">252\u00a0MB</b></p>');
    expect(h0).toContain('<p class="amx__row-read" data-hl="mlp">MLP（18sbh）：<b data-v="mlp">101\u00a0MB</b>，什么都不开时 <b data-v="mlp0">453\u00a0MB</b></p>');
    expect(h0).toContain('<p class="amx__row-read" data-hl="ln">LayerNorm 的输入（4sbh）：<b data-v="ln">101\u00a0MB</b>，什么都不开时 <b data-v="ln0">101\u00a0MB</b></p>');
    expect(h0).toContain('<p class="amx__row-read" data-hl="mask">两个 dropout 的 mask（2sbh）：<b data-v="mask">50.3\u00a0MB</b>，什么都不开时 <b data-v="mask0">50.3\u00a0MB</b></p>');
    expect(h0).toContain('<p class="amx__row-read">每层 <b data-v="layer">579\u00a0MB</b>，是什么都不开的 <b data-v="ratio">20.2%</b>；96\u00a0层 <b data-v="model">55.6\u00a0GB</b>，什么都不开时 <b data-v="model0">275\u00a0GB</b></p>');
    expect([...h0.matchAll(/<p class="amx__row-read"(?: data-hl="(\w+)")?>/g)].map((m) => m[1] ?? '-')).toEqual(['score', 'attn', 'mlp', 'ln', 'mask', '-']);
    expect(h0).toContain('aria-label="序列长度 2048、张量并行 8，序列并行关、选择性重算关、FlashAttention 关：每层 579\u00a0MB，是什么都不开的 20.2%；96\u00a0层 55.6\u00a0GB"');
    expect(h0).toContain('<div class="amx" data-s="2048" data-t="8" data-sp="0" data-sel="0" data-fa="0">');
    const all = render(1, 3, 1, 1, 0);
    expect(['score', 'layer', 'ratio', 'model'].map((k) => v(all, k))).toEqual(['0', '107\u00a0MB', '3.73%', '10.3\u00a0GB']);
    expect(all).toContain('aria-label="序列长度 2048、张量并行 8，序列并行开、选择性重算开、FlashAttention 关：每层 107\u00a0MB，是什么都不开的 3.73%；96\u00a0层 10.3\u00a0GB"');
    const big = render(5, 0, 0, 0, 1);
    expect(['score', 'score0', 'layer', 'ratio', 'model', 'model0'].map((k) => v(big, k))).toEqual(['0', '515\u00a0GB', '13.7\u00a0GB', '2.59%', '1.31\u00a0TB', '50.8\u00a0TB']);
    expect(big).toContain('<text class="amx__total" x="354" y="34">529\u00a0GB</text><text class="amx__total" x="112.21" y="58">13.7\u00a0GB</text>');
    expect(big).toContain('<div class="amx" data-s="32768" data-t="1" data-sp="0" data-sel="0" data-fa="1">');
  });

  it('the explorer starts at s = 2048, t = 8 with every switch off, with the five slider labels and the note', () => {
    const html = renderToStaticMarkup(<ActMemExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="每层存多少激活：拖动序列长度和张量并行度，开关序列并行、选择性重算和 FlashAttention，看每一项怎样变">');
    expect(html).toContain(
      '<p class="amx__note">示意：按 2205.05198 v1 §4.1 的账算一层 Transformer 存下的激活，GPT-3 175B 的形状（隐藏维度 12288、96 个头、96 层），micro-batch 为 1；激活按 16 位存，dropout 的 mask 每个元素 1 字节，MB、GB、TB 按 10 进制。只算 Transformer 层里的激活，不算嵌入、输出层和流水线在途的 micro-batch。张量并行时，LayerNorm 的输入、两个 dropout 的 mask、QKV 和 MLP 第一个线性层的输入（共 10sbh）每张卡存一份完整的，别的项除以 t；序列并行把这 10sbh 也按序列切成 1/t，t = 1 时开不开一样。选择性重算不存分数和 softmax 这一段（QKᵀ、softmax、softmax 的 dropout、乘 V），反向时重算；FlashAttention 也不存这一段（反向时重算分数，dropout 的 mask 由随机数状态重新生成），这是本页推的，不算它每行存的 softmax 统计量；两个都开时这一项也只去掉一次。整层重算每层只存输入，不在图里。图里的数都按这些设定精确算出。每根条右边的小色块按条里从左往右的顺序各对应一段，窄的段也可以指着它的色块。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['序列长度 s', '张量并行 t', '序列并行', '选择性重算', 'FlashAttention']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['2048', '8', '关', '关', '关']);
    expect(html).toContain('<div class="amx" data-s="2048" data-t="8" data-sp="0" data-sel="0" data-fa="0">');
    expect(html).not.toContain('<!--');
  });

  it('AM_PARAMS: the two sliders and the three switches, with every step’s format', () => {
    expect(AM_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(AM_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['s', '序列长度 s', 0, 5, 1],
      ['t', '张量并行 t', 0, 3, 3],
      ['sp', '序列并行', 0, 1, 0],
      ['sel', '选择性重算', 0, 1, 0],
      ['fa', 'FlashAttention', 0, 1, 0],
    ]);
    expect(AM_SEQS.map((_, i) => AM_PARAMS[0].format(i))).toEqual(['1024', '2048', '4096', '8192', '16384', '32768']);
    expect(AM_TPS.map((_, i) => AM_PARAMS[1].format(i))).toEqual(['1', '2', '4', '8']);
    for (const p of AM_PARAMS.slice(2)) expect([0, 1].map(p.format)).toEqual(['关', '开']);
  });
});
