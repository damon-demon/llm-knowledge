import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import QloraExplorer, { QloraPlot } from '../../src/components/viz/QloraExplorer';
import { LR_MODULES, lrLinearParams, lrMemLora, lrTrainable } from '../../src/lib/lora-budget';
import { LLAMA3_8B, LLAMA32_1B, countParams } from '../../src/lib/param-count';
import {
  DQ_BLOCK,
  INT4,
  LLAMA3_70B,
  NF4,
  QL_B_INIT,
  QL_BLOCKS,
  QL_M_INIT,
  QL_MODELS,
  QL_N,
  QL_R_INIT,
  QL_RANKS,
  QLX,
  qlBlockMse,
  qlConstBits,
  qlHistogram,
  qlMemory,
  qlNearest,
  qlReadouts,
  qlSamples,
  qlxRowY,
  qlxV,
  qlxX,
} from '../../src/lib/qlora-nf4';

const ALL = LR_MODULES.map(() => true);
const render = (m: number, r: number, block: number, dq: boolean) => renderToStaticMarkup(<QloraPlot m={m} r={r} block={block} dq={dq} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const KEYS = ['full', 'lora', 'qlora', 'bits', 'consts', 'nf4', 'int4'] as const;
const readouts = (html: string) => KEYS.map((key) => v(html, key));

describe('the levels and the bits', () => {
  it('NF4 has 16 ascending values from -1 to 1 with an exact 0, 7 below it and 8 above; INT4 has the 15 values k/7', () => {
    expect(NF4).toHaveLength(16);
    for (let i = 1; i < 16; i++) expect(NF4[i]).toBeGreaterThan(NF4[i - 1]);
    expect([NF4[0], NF4[7], NF4[15]]).toEqual([-1, 0, 1]);
    expect(NF4.filter((x) => x < 0)).toHaveLength(7);
    expect(NF4.filter((x) => x > 0)).toHaveLength(8);
    // 分位数格点中间密、两头稀：0 右边的间隔约 0.08，最右边的约 0.28（负的一边是 0.09 和 0.30）
    expect(NF4[8] - NF4[7]).toBeLessThan(0.08);
    expect(NF4[15] - NF4[14]).toBeGreaterThan(0.27);
    expect(INT4).toHaveLength(15);
    expect(INT4).toEqual(Array.from({ length: 15 }, (_, i) => (i - 7) / 7));
    expect([INT4[0], INT4[7], INT4[14]]).toEqual([-1, 0, 1]);
  });

  it('the constants cost 32/B bits per weight, and 8/B + 32/(256 B) with double quantization: 0.5 and 0.126953125 at B = 64', () => {
    expect(DQ_BLOCK).toBe(256);
    expect(qlConstBits(64, false)).toBe(0.5);
    expect(qlConstBits(64, true)).toBe(8 / 64 + 32 / 16384);
    expect(qlConstBits(64, true)).toBe(0.126953125);
    expect(qlConstBits(64, false) - qlConstBits(64, true)).toBe(0.373046875);
    expect(QL_BLOCKS.map((b) => qlConstBits(b, false))).toEqual([1, 0.5, 0.25, 0.125]);
    expect(QL_BLOCKS.map((b) => qlConstBits(b, true))).toEqual([0.25390625, 0.126953125, 0.0634765625, 0.03173828125]);
    for (const bad of [0, -64, 1.5, NaN]) expect(() => qlConstBits(bad, true)).toThrow(`block size ${bad} must be a positive integer`);
    expect(qlConstBits(1, false)).toBe(32);
  });
});

describe('the memory', () => {
  it('Llama 3 8B, all seven layers at r = 64, blocks of 64 with double quantization: 128.5, 18.7 and 8.4 GB of model states', () => {
    const m = qlMemory(LLAMA3_8B, 64, 64, true);
    expect(m.full).toBe(16 * 8_030_261_248);
    expect(m.lora).toBe(18_744_877_056);
    expect(m.w4).toBe(6_979_321_856 / 2);
    expect(m.consts).toBe(110_755_840);
    expect(m.rest).toBe(2 * (8_030_261_248 - 6_979_321_856));
    expect(m.train).toBe(16 * 167_772_160);
    expect(m.qlora).toBe(8_386_650_112);
    expect(m.qlora).toBe(m.w4 + m.consts + m.rest + m.train);
    // LoRA 的一根和 lora 那一页的数一致：r = 16 时 16,731,611,136 字节
    expect(qlMemory(LLAMA3_8B, 16, 64, true).lora).toBe(lrMemLora(LLAMA3_8B, lrTrainable(LLAMA3_8B, ALL, 16)));
    expect(qlMemory(LLAMA3_8B, 16, 64, true).lora).toBe(16_731_611_136);
  });

  it('Llama 3 70B has 70,553,706,496 parameters, 68,451,041,280 of them in linear layers; the 1B shares its embedding, counted once', () => {
    expect(countParams(LLAMA3_70B).total).toBe(70_553_706_496);
    expect(lrLinearParams(LLAMA3_70B)).toBe(68_451_041_280);
    expect(qlMemory(LLAMA3_70B, 64, 64, true).qlora).toBe(52_771_110_912);
    expect(qlMemory(LLAMA3_70B, 16, 64, true).qlora).toBe(42_830_610_432);
    expect(countParams(LLAMA32_1B).total - lrLinearParams(LLAMA32_1B)).toBe(128256 * 2048 + 33 * 2048);
    expect(qlMemory(LLAMA32_1B, 64, 64, true).qlora).toBe(1_748_873_216);
    expect(QL_MODELS.map((x) => x.name)).toEqual(['Llama 3.2 1B', 'Llama 3 8B', 'Llama 3 70B']);
  });

  it('every axis holds the LoRA bar at r = 256 and none holds full fine-tuning', () => {
    for (const { c, axis, step } of QL_MODELS) {
      expect(qlMemory(c, 256, 32, false).lora / 1e9).toBeLessThan(axis);
      expect(qlMemory(c, 8, 256, true).full / 1e9).toBeGreaterThan(axis);
      expect(Number.isInteger(axis / step)).toBe(true);
    }
  });
});

describe('the samples and the errors', () => {
  it('each sample is a sum of 12 uniforms k / 2^32 minus 6, exact in floating point', () => {
    const xs = qlSamples();
    expect(xs).toHaveLength(QL_N);
    expect(xs.slice(0, 3)).toEqual([4664551012 / 2 ** 32, -10265902048 / 2 ** 32, 4230142575 / 2 ** 32]);
    for (const x of xs) {
      expect(Number.isInteger(x * 2 ** 32)).toBe(true);
      expect(Math.abs(x)).toBeLessThan(6);
    }
    expect(qlSamples(QL_N, 1)).toEqual(xs);
    // 换一个种子和个数：和 Python 的 samples(4, 2) 逐位相同
    expect(qlSamples(4, 2).map((x) => x * 2 ** 32)).toEqual([550189941, -2883515340, -5160891484, 4011481162]);
  });

  it('a tie goes to the lower level: 1/14 is as far from 0 as from 1/7', () => {
    expect(qlNearest(1 / 14, INT4)).toBe(7);
    expect(qlNearest(-1 / 14, INT4)).toBe(6);
    expect(qlNearest(1, NF4)).toBe(15);
    expect(qlNearest(-1, NF4)).toBe(0);
    expect(qlNearest(0.0398, NF4)).toBe(8);
    expect(qlNearest(0.0397, NF4)).toBe(7);
  });

  it('the absmax of each block comes back exactly, and NF4 beats INT4 at every block size; both grow with the block', () => {
    expect(qlBlockMse([0.5, -2, 1, 0], NF4, 4)).toBe(((0.5 - 2 * 0.24611230194568634) ** 2 + 0 + (1 - 2 * 0.44070982933044434) ** 2 + 0) / 4);
    expect(qlBlockMse([3, -3], INT4, 1)).toBe(0);
    const xs = qlSamples();
    const nf4 = QL_BLOCKS.map((b) => qlBlockMse(xs, NF4, b));
    const int4 = QL_BLOCKS.map((b) => qlBlockMse(xs, INT4, b));
    nf4.forEach((x, i) => expect(x).toBeLessThan(int4[i]));
    for (let i = 1; i < QL_BLOCKS.length; i++) {
      expect(nf4[i]).toBeGreaterThan(nf4[i - 1]);
      expect(int4[i]).toBeGreaterThan(int4[i - 1]);
    }
    expect(() => qlBlockMse(xs, NF4, 3)).toThrow('4096 samples do not split into blocks of 3');
    expect(() => qlBlockMse(xs, NF4, 0)).toThrow('block size 0 must be a positive integer');
    // 没有数时均方误差没有定义：报错，不返回 NaN（Python 的 block_mse 一样）
    expect(() => qlBlockMse([], NF4, 64)).toThrow('no samples');
  });

  it('the histogram counts every sample once, and every block puts its absmax at -1 or 1', () => {
    const xs = qlSamples();
    for (const b of QL_BLOCKS) {
      const h = qlHistogram(xs, b, QLX.BINS);
      expect(h.reduce((s, c) => s + c, 0)).toBe(QL_N);
      expect(h[0] + h[QLX.BINS - 1]).toBeGreaterThanOrEqual(QL_N / b);
    }
    // 换一个格数：4 格时中间两格多、两边少，左右不对称
    expect(qlHistogram(xs, 64, 4)).toEqual([428, 1623, 1607, 438]);
    expect(qlHistogram(xs, 64, 2)).toEqual([2051, 2045]);
    expect(() => qlHistogram(xs, 3, 4)).toThrow('4096 samples do not split into blocks of 3');
  });
});

describe('the readouts', () => {
  it('start (Llama 3 8B, r = 64, blocks of 64, double quantization on) and the corners', () => {
    expect([QL_M_INIT, QL_RANKS[QL_R_INIT], QL_BLOCKS[QL_B_INIT]]).toEqual([1, 64, 64]);
    expect(Object.values(qlReadouts(LLAMA3_8B, 64, 64, true))).toEqual(['128.5 GB', '18.7 GB', '8.4 GB', '4.127', '0.127', '8.60 × 10⁻³', '11.76 × 10⁻³']);
    expect(Object.values(qlReadouts(LLAMA32_1B, 8, 32, false))).toEqual(['19.8 GB', '2.6 GB', '1.2 GB', '5.000', '1.000', '7.67 × 10⁻³', '9.40 × 10⁻³']);
    expect(Object.values(qlReadouts(LLAMA3_70B, 256, 256, true))).toEqual(['1128.9 GB', '194.1 GB', '91.7 GB', '4.032', '0.032', '9.72 × 10⁻³', '16.09 × 10⁻³']);
    expect(qlReadouts(LLAMA3_70B, 64, 64, true).qlora).toBe('52.8 GB');
    expect(qlReadouts(LLAMA3_70B, 32, 64, true).qlora).toBe('46.1 GB');
  });

  it('no readout of the 144 positions lies near a rounding midpoint', () => {
    const far = (x: number, scale: number) => {
      const f = x * scale - Math.floor(x * scale);
      return Math.abs(f - 0.5) > 1e-3;
    };
    for (const { c } of QL_MODELS)
      for (const r of QL_RANKS)
        for (const b of QL_BLOCKS)
          for (const dq of [true, false]) {
            const m = qlMemory(c, r, b, dq);
            for (const x of [m.full, m.lora, m.qlora]) expect(far(x / 1e9, 10)).toBe(true);
            expect(far(qlConstBits(b, dq), 1000)).toBe(true);
          }
    const xs = qlSamples();
    for (const b of QL_BLOCKS) for (const lv of [NF4, INT4]) expect(far(qlBlockMse(xs, lv, b) * 1e3, 100)).toBe(true);
  });
});

describe('the plot', () => {
  it('three bars with 1, 2 and 4 pieces; full fine-tuning runs past the axis with an arrow; the GPU lines inside the axis', () => {
    const html = render(1, 64, 64, true);
    expect(count(html, /class="qlx__bar"/g)).toBe(3);
    expect(count(html, /<rect class="qlx__seg qlx__seg--\w+" x=/g)).toBe(7);
    expect(count(html, /<polygon class="qlx__seg qlx__seg--train"/g)).toBe(1);
    expect(html).toContain(`<rect class="qlx__seg qlx__seg--train" x="${QLX.X0}" y="44" width="${QLX.X1 - QLX.X0}" height="12"></rect>`);
    const m = qlMemory(LLAMA3_8B, 64, 64, true);
    expect(html).toContain(`<text class="qlx__val" x="${qlxX(m.qlora, 30) + 4}" y="93.5">8.4 GB</text>`);
    expect(html).toContain(`<text class="qlx__val" x="${QLX.X1 + 10}" y="53.5">128.5 GB</text>`);
    expect(count(html, /class="qlx__gpu"/g)).toBe(1);
    expect(count(render(2, 64, 64, true), /class="qlx__gpu"/g)).toBe(3);
    expect(count(render(0, 64, 64, true), /class="qlx__gpu"/g)).toBe(0);
    expect(html).toContain(`<text x="${qlxX(24e9, 30)}" y="37" text-anchor="middle">24</text>`);
    expect(count(render(2, 64, 64, true), />显卡（GB）</g)).toBe(1);
    expect(render(0, 64, 64, true)).not.toContain('显卡');
    expect([qlxRowY(0), qlxRowY(2), qlxX(0, 30), qlxX(30e9, 30), qlxX(1e12, 30)]).toEqual([50, 90, QLX.X0, QLX.X1, QLX.X1]);
    expect(() => qlxRowY(3)).toThrow('row 3 out of range');
    expect(() => qlxX(-1, 30)).toThrow('memory -1 must be non-negative');
    // 换一个横轴：48 GB 的轴上 24 GB 在正中间
    expect(qlxX(24e9, 48)).toBe((QLX.X0 + QLX.X1) / 2);
  });

  it('the pieces of the QLoRA bar are the 4-bit weights, the constants, the BF16 rest and the trained part, in that order', () => {
    const html = render(1, 64, 32, false);
    const bar = /data-row="QLoRA">(.*?)<\/g>/.exec(html)?.[1] ?? '';
    expect([...bar.matchAll(/qlx__seg--(\w+)/g)].map((x) => x[1])).toEqual(['w4', 'const', 'bf16', 'train']);
    const lora = /data-row="LoRA">(.*?)<\/g>/.exec(html)?.[1] ?? '';
    expect([...lora.matchAll(/qlx__seg--(\w+)/g)].map((x) => x[1])).toEqual(['bf16', 'train']);
    // 哪一段是哪一段：每段的 x 和宽度由 qlMemory 和 qlxX 算出，对调两段或把 LoRA 的 BF16 段写错时宽度对不上；图例的色块和名字成对
    const mem = qlMemory(LLAMA3_8B, 64, 32, false);
    const pieces = (row: number, segs: [string, number][]) => {
      let at = 0;
      return segs
        .map(([k, bytes]) => {
          const x0 = qlxX(at, QL_MODELS[1].axis);
          at += bytes;
          const w = Number((qlxX(at, QL_MODELS[1].axis) - x0).toFixed(2));
          return `<rect class="qlx__seg qlx__seg--${k}" x="${x0}" y="${qlxRowY(row) - QLX.BAR / 2}" width="${w}" height="${QLX.BAR}"></rect>`;
        })
        .join('');
    };
    expect(lora).toContain(pieces(1, [['bf16', mem.lora - mem.train], ['train', mem.train]]));
    expect(bar).toContain(pieces(2, [['w4', mem.w4], ['const', mem.consts], ['bf16', mem.rest], ['train', mem.train]]));
    for (const [k, name] of [['bf16', 'BF16 的参数'], ['w4', '4 bit 的权重'], ['const', '量化常数'], ['train', '训练的参数、梯度和 Adam 状态']]) {
      expect(html).toMatch(new RegExp(`class="qlx__seg qlx__seg--${k} qlx__dead"[^>]*></rect><text class="qlx__name"[^>]*>${name}</text>`));
    }
  });

  it('16 NF4 ticks and 15 INT4 ticks on the -1 to 1 axis, 32 histogram bars, and the keys', () => {
    const html = render(1, 64, 64, true);
    const row = (k: string) => new RegExp(`data-hl="${k}" data-n="(\\d+)">(.*?)</g>`).exec(html);
    expect(row('nf4')?.[1]).toBe('16');
    expect(count(row('nf4')?.[2] ?? '', /class="qlx__lv"/g)).toBe(16);
    expect(count(row('int4')?.[2] ?? '', /class="qlx__lv"/g)).toBe(15);
    expect([qlxV(-1), qlxV(0), qlxV(1)]).toEqual([QLX.X0, (QLX.X0 + QLX.HX1) / 2, QLX.HX1]);
    expect(() => qlxV(1.01)).toThrow('value 1.01 is outside [-1, 1]');
    expect(count(html, /class="qlx__hist"/g)).toBe(QLX.BINS);
    const hist = (h: string) => [...h.matchAll(/<rect class="qlx__hist"[^>]*>/g)].map((x) => x[0]).join('');
    expect(hist(render(1, 64, 32, true))).not.toBe(hist(render(1, 64, 256, true)));
    expect(hist(render(1, 64, 64, false))).toBe(hist(html));
    expect(html).toContain(`height="${QLX.HBASE - QLX.HTOP}"></rect>`);
    expect(count(html, /data-hl="mem"/g)).toBe(4);
    expect(count(html, /data-hl="bits"/g)).toBe(1);
    expect(count(html, /data-hl="nf4"/g)).toBe(2);
    expect(count(html, /data-hl="int4"/g)).toBe(2);
    expect(count(html, /data-hl=/g)).toBe(9);
    // 读数的 key 挂在各自那一行，NF4 那一排在上（y = 202）、INT4 在下（y = 220）：两行对调时个数不变，这几条会失败
    expect(html).toMatch(/<p class="qlx__row" data-hl="mem">显存（不含激活）：/);
    expect(html).toMatch(/<p class="qlx__row" data-hl="bits">4 bit 的权重平均每个 /);
    expect(html).toMatch(/<p class="qlx__row" data-hl="nf4">NF4 的均方误差：/);
    expect(html).toMatch(/<p class="qlx__row" data-hl="int4">INT4 的均方误差：/);
    expect(row('nf4')?.[2]).toContain(`<text class="qlx__label" x="4" y="${QLX.NF4Y + 3.5}">NF4</text>`);
    expect(row('int4')?.[2]).toContain(`<text class="qlx__label" x="4" y="${QLX.INT4Y + 3.5}">INT4</text>`);
    expect(readouts(html)).toEqual(Object.values(qlReadouts(LLAMA3_8B, 64, 64, true)));
    expect(html).toContain('data-model="Llama 3 8B" data-r="64" data-block="64" data-dq="on"');
  });

  it('the explorer starts at Llama 3 8B, r = 64, blocks of 64 and double quantization on', () => {
    const html = renderToStaticMarkup(<QloraExplorer />);
    expect([...html.matchAll(/class="viz-slider__label"><span>([^<]*)</g)].map((x) => x[1])).toEqual(['模型', '秩 r', '块大小', '双重量化']);
    expect([...html.matchAll(/aria-valuetext="([^"]*)"/g)].map((x) => x[1])).toEqual(['Llama 3 8B', '64', '64', '开']);
    expect(readouts(html)).toEqual(['128.5 GB', '18.7 GB', '8.4 GB', '4.127', '0.127', '8.60 × 10⁻³', '11.76 × 10⁻³']);
    expect(html).toContain('示意，不含激活：');
  });
});
