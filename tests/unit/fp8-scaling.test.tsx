import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import Fp8ScaleExplorer, { F8_PARAMS, Fp8ScalePlot } from '../../src/components/viz/Fp8ScaleExplorer';
import {
  F8_C,
  F8_FS,
  F8_GRANS,
  F8_INIT,
  F8_NAMES,
  F8_OUT,
  F8_SCALE_BITS,
  F8_SEED,
  F8_SHAPE,
  F8_T,
  F8X,
  f8Base,
  f8Block,
  f8Frac,
  f8Int,
  f8Matrix,
  f8MxScale,
  f8P3,
  f8Pct,
  f8Quant,
  f8Readouts,
  f8Scale,
  f8Stats,
  f8xBarX,
  f8xLeft,
  f8xMid,
  f8xY,
  type F8Gran,
} from '../../src/lib/fp8-scaling';
import { e4m3 } from '../../src/lib/low-bit';
import { mulberry32 } from '../../src/lib/mulberry32';

const render = (fi: number) => renderToStaticMarkup(<Fp8ScalePlot fi={fi} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
// 每档一行：倍数、参与平均的个数、X 的 amax（原样）、逐张量的 γ，后面每种粒度一段（tensor、tile、block、mx），依次是误差（原样）、误差、变成 0 的个数、比例、scale 的个数、每个值摊的 scale 位数。
// solutions/distributed/fp8_training.py 的 figure_* 按同样的次序算，test_fp8_training.py 读这张表逐个核对
const TABLE = `1 65,280 1.8573854572605342 0.00415 | 0.02260584931904644 2.26% 1 0.00153% 1 1/2048 | 0.022428603629312975 2.24% 1 0.00153% 512 1/4 | 0.02261436098963389 2.26% 1 0.00153% 4 1/512 | 0.022509398648421736 2.25% 1 0.00153% 2,048 1/4
10 65,280 16.304401480592787 0.0364 | 0.02263508545783686 2.26% 3 0.00460% 1 1/2048 | 0.022482223613668893 2.25% 1 0.00153% 512 1/4 | 0.02262200391262784 2.26% 2 0.00306% 4 1/512 | 0.022514750331075983 2.25% 1 0.00153% 2,048 1/4
100 65,280 163.04401480592787 0.364 | 0.023474625615242068 2.35% 28 0.0429% 1 1/2048 | 0.02273376072161983 2.27% 9 0.0138% 512 1/4 | 0.023059681304375263 2.31% 16 0.0245% 4 1/512 | 0.022579529828602007 2.26% 4 0.00613% 2,048 1/4
1,000 65,280 1630.4401480592787 3.64 | 0.03272458642773235 3.27% 325 0.498% 1 1/2048 | 0.02396993317301743 2.40% 51 0.0781% 512 1/4 | 0.02746066342948389 2.75% 162 0.248% 4 1/512 | 0.022982230357566306 2.30% 16 0.0245% 2,048 1/4
10,000 65,280 16304.401480592787 36.4 | 0.1194917257003218 11.9% 3,171 4.86% 1 1/2048 | 0.03648736570690251 3.65% 449 0.688% 512 1/4 | 0.0705048851065875 7.05% 1,553 2.38% 4 1/512 | 0.027215593815131677 2.72% 144 0.221% 2,048 1/4
100,000 65,280 163044.01480592787 364 | 0.6247221729745609 62.5% 29,280 44.9% 1 1/2048 | 0.13187075863587253 13.2% 4,316 6.61% 512 1/4 | 0.32008662067609833 32.0% 14,460 22.2% 4 1/512 | 0.056970344940794955 5.70% 1,462 2.24% 2,048 1/4`.split('\n');
const ROWS = TABLE.map((t) => {
  const [head, ...parts] = t.split(' | ');
  const [f, n, amax, gamma] = head.split(' ');
  return { f, n, amax, gamma, by: Object.fromEntries(F8_GRANS.map((g, j) => [g, parts[j].split(' ')])) as Record<F8Gran, string[]> };
});
const line = (fi: number) => {
  const s = f8Stats(fi);
  const r = f8Readouts(fi);
  return `${r.f} ${r.n} ${s.amax} ${r.gamma} | ${F8_GRANS.map((g) => `${s.by[g].err} ${r.by[g].err} ${r.by[g].zero} ${r.by[g].share} ${r.by[g].scales} ${r.by[g].bits}`).join(' | ')}`;
};
const SETTINGS = F8_FS.map((_, i) => i);
/** 测试里自己写的一遍：逐块求 amax、scale，再逐个量化；只看离群通道以外、不是 0 的值 */
function direct(fi: number, br: number, bc: number, mx: boolean) {
  const x = f8Matrix(fi);
  const xh = new Array<number>(x.length);
  for (let i0 = 0; i0 < F8_T; i0 += br)
    for (let j0 = 0; j0 < F8_C; j0 += bc) {
      const idx: number[] = [];
      for (let i = i0; i < i0 + br; i++) for (let j = j0; j < j0 + bc; j++) idx.push(i * F8_C + j);
      const amax = Math.max(...idx.map((k) => Math.abs(x[k])));
      const g = mx ? 2 ** Math.ceil(Math.log2(amax / 448)) : amax / 448;
      for (const k of idx) xh[k] = e4m3(x[k] / g) * g;
    }
  let sum = 0;
  let zero = 0;
  let n = 0;
  for (let k = 0; k < x.length; k++) {
    if (k % F8_C === 20 || x[k] === 0) continue;
    n += 1;
    sum += Math.abs(xh[k] - x[k]) / Math.abs(x[k]);
    if (xh[k] === 0) zero += 1;
  }
  return { err: sum / n, zero, n };
}

describe('the data: X is 256 × 256 from mulberry32 seed 1, the 20th channel times the slider’s factor', () => {
  it('the constants and the slider’s start: 1,000 times', () => {
    expect([F8_T, F8_C, F8_SEED, F8_OUT, F8_INIT]).toEqual([256, 256, 1, 20, 3]);
    expect(F8_FS).toEqual([1, 10, 100, 1000, 10000, 100000]);
    expect(F8_GRANS).toEqual(['tensor', 'tile', 'block', 'mx']);
    expect(F8_NAMES).toEqual({ tensor: '逐张量', tile: '1×128', block: '128×128', mx: '微缩放 1×32' });
    expect(F8_SHAPE).toEqual({ tile: [1, 128], block: [128, 128], mx: [1, 32] });
    expect(F8_SCALE_BITS).toEqual({ tensor: 32, tile: 32, block: 32, mx: 8 });
  });

  it('each value is four uniforms from mulberry32(1) summed, minus 2, row by row', () => {
    const b = f8Base();
    expect(b.length).toBe(65536);
    const r = mulberry32(1);
    const want = Array.from({ length: 65536 }, () => r() + r() + r() + r() - 2);
    expect(b).toEqual(want);
    expect(b.slice(0, 4)).toEqual([0.13830766920000315, 0.5830634029116482, 0.36467934236861765, -1.0553046201821417]);
    // 第 0 行、第 1 行的第 20 个通道；第 20 个通道最大的在第 99 行，整个矩阵最大的是第 55025 个（第 214 行第 241 列）
    expect([b[20], b[256 + 20]]).toEqual([-0.22572755021974444, 0.7209105144720525]);
    expect(Math.max(...Array.from({ length: 256 }, (_, i) => Math.abs(b[i * 256 + 20])))).toBe(Math.abs(b[99 * 256 + 20]));
    expect(Math.abs(b[99 * 256 + 20])).toBe(1.6304401480592787);
    expect(Math.max(...b.map(Math.abs))).toBe(Math.abs(b[55025]));
    expect(Math.abs(b[55025])).toBe(1.8573854572605342);
    // 没有恰好是 0 的值：65,280 个都参与平均
    expect(b.some((v) => v === 0)).toBe(false);
    // 算一次存起来：再取还是同一个数组
    expect(f8Base()).toBe(b);
  });

  it('f8Matrix multiplies only the 20th channel, and refuses settings outside 0 to 5', () => {
    const b = f8Base();
    for (const fi of SETTINGS) {
      const x = f8Matrix(fi);
      expect(x.length).toBe(65536);
      for (let k = 0; k < x.length; k++) if (x[k] !== (k % 256 === 20 ? b[k] * F8_FS[fi] : b[k])) throw new Error(`${fi} ${k}`);
    }
    expect(Math.abs(f8Matrix(3)[99 * 256 + 20])).toBe(1630.4401480592787);
    expect(f8Matrix(5).length).toBe(65536);
    for (const bad of [-1, 6, 0.5, Number.NaN]) expect(() => f8Matrix(bad)).toThrow(`the setting is an integer from 0 to 5, got ${bad}`);
  });

  it('reads e4m3 and E4M3_MAX from low-bit.ts and mulberry32 from mulberry32.ts', async () => {
    vi.resetModules();
    vi.doMock('../../src/lib/low-bit', () => ({ E4M3_MAX: 100, e4m3: (v: number) => Math.trunc(v) }));
    const lb = await import('../../src/lib/fp8-scaling');
    // γ = amax/100；3.5/2 截成 1，乘回 2
    expect(lb.f8Scale(200)).toBe(2);
    expect(lb.f8Quant([3.5, -200], 1, 2, 'tensor')).toEqual({ xh: [2, -200], scales: [2] });
    vi.doUnmock('../../src/lib/low-bit');
    vi.resetModules();
    vi.doMock('../../src/lib/mulberry32', () => ({ mulberry32: () => () => 0.75 }));
    const mb = await import('../../src/lib/fp8-scaling');
    expect(mb.f8Base().slice(0, 3)).toEqual([1, 1, 1]);
    expect(mb.f8Matrix(2)[20]).toBe(100);
    vi.doUnmock('../../src/lib/mulberry32');
    vi.resetModules();
  });
});

describe('scales: amax/448 (counted as FP32, computed in float64), the micro-scaling one rounded up to a power of two', () => {
  it('f8Scale: amax/448, 1 for an all-zero block or one whose amax/448 underflows to 0, and its guard', () => {
    expect([f8Scale(448), f8Scale(896), f8Scale(1), f8Scale(0)]).toEqual([1, 2, 1 / 448, 1]);
    expect(f8Scale(Number.MAX_VALUE)).toBe(Number.MAX_VALUE / 448);
    // amax 不超过 224 × 2^−1074 时 amax/448 下溢成 0，取 1：量化完是 0，没有 NaN
    expect([f8Scale(5e-324), f8Scale(224 * 2 ** -1074), f8Scale(225 * 2 ** -1074), f8Scale(1e-300)]).toEqual([1, 1, 2 ** -1074, 1e-300 / 448]);
    for (const g of ['tensor', 'tile', 'block'] as const) expect(f8Quant([5e-324, 0, -224 * 2 ** -1074], 1, 3, g)).toEqual({ xh: [0, 0, -0], scales: [1] });
    for (const bad of [-1e-300, Number.NaN, Number.POSITIVE_INFINITY]) expect(() => f8Scale(bad)).toThrow(`amax must be a finite number >= 0, got ${bad}`);
  });

  it('f8MxScale: the smallest power of two not below amax/448, between 2^-127 and 2^127 (2506.08027 v2 appendix A.1)', () => {
    const u = 2 ** -52;
    expect([f8MxScale(448), f8MxScale(448 * (1 + u)), f8MxScale(448 * (1 - u / 2)), f8MxScale(3 * 448), f8MxScale(1)]).toEqual([1, 2, 1, 4, 2 ** -8]);
    // 这时 Math.log2 估出来的是整数 100，要往上改一个
    expect(f8MxScale(448 * 2 ** 100 * (1 + u))).toBe(2 ** 101);
    // 下限：2^−127 本身，比它小的也取 2^−127；全是 0 也是 2^−127
    expect([f8MxScale(448 * 2 ** -127), f8MxScale(448 * 2 ** -128), f8MxScale(0), f8MxScale(448 * 2 ** -127 * (1 + u))]).toEqual([2 ** -127, 2 ** -127, 2 ** -127, 2 ** -126]);
    // 上限：2^127 本身，比它大的也取 2^127
    expect([f8MxScale(448 * 2 ** 127), f8MxScale(448 * 2 ** 127 * (1 + u)), f8MxScale(Number.MAX_VALUE), f8MxScale(448 * 2 ** 126 * (1 + u))]).toEqual([2 ** 127, 2 ** 127, 2 ** 127, 2 ** 127]);
    expect(f8MxScale(448 * 2 ** 126)).toBe(2 ** 126);
    for (const bad of [-1e-300, Number.NaN, Number.POSITIVE_INFINITY]) expect(() => f8MxScale(bad)).toThrow(`amax must be a finite number >= 0, got ${bad}`);
  });

  it('f8MxScale corrects a Math.log2 that is one too high or one too low', () => {
    // 估出来的比该取的指数多 1 或少 1（这里的 log2 用 log10 换算，减 1e-9 再向上取整，对 8、5、2^−20 给出 3、3、−20）
    const ceil2 = (v: number) => Math.ceil(Math.log10(v) / Math.log10(2) - 1e-9);
    expect([ceil2(8), ceil2(5), ceil2(2 ** -20)]).toEqual([3, 3, -20]);
    const spy = vi.spyOn(Math, 'log2');
    // 断言失败时也还原 Math.log2（low-bit.ts 的 e4m3 也用它），免得后面的测试跟着错
    try {
      for (const [amax, want] of [
        [448 * 8, 8],
        [448 * 5, 8],
        [448 * 2 ** -20, 2 ** -20],
      ] as const) {
        spy.mockImplementation((v: number) => ceil2(v) + 1);
        expect(f8MxScale(amax), `${amax} high`).toBe(want);
        spy.mockImplementation((v: number) => ceil2(v) - 1);
        expect(f8MxScale(amax), `${amax} low`).toBe(want);
      }
    } finally {
      spy.mockRestore();
    }
  });
});

describe('blocks: whole tensor, 1×128, 128×128 and 1×32, smaller at the edges', () => {
  it('f8Block and its guards', () => {
    expect(f8Block('tensor', 5, 300)).toEqual([5, 300]);
    expect(f8Block('tile', 1, 1)).toEqual([1, 128]);
    expect(f8Block('block', 256, 256)).toEqual([128, 128]);
    expect(f8Block('mx', 2, 64)).toEqual([1, 32]);
    expect(() => f8Block('row' as F8Gran, 1, 1)).toThrow('the granularity is tensor, tile, block or mx, got row');
    for (const [r, c] of [
      [0, 1],
      [1, 0],
      [1.5, 1],
      [1, 1.5],
      [1, Number.NaN],
    ])
      expect(() => f8Block('tile', r, c)).toThrow(`the shape must be positive integers, got ${r} × ${c}`);
  });

  it('f8Quant: one scale a block, blocks in row order, edge blocks smaller, the input unchanged', () => {
    // 2 × 130：1×128 时每行两块（128 个和 2 个）；128×128 时两块（2 行 × 128 列和 2 行 × 2 列）；1×32 时每行五块（最后一块 2 个）；每行最后一个是 896，别的是 ±1、±0.5、±0.25、0
    const V = [-1, -0.5, -0.25, 0, 0.25, 0.5, 1];
    const x = Object.freeze(Array.from({ length: 260 }, (_, k) => (k % 130 === 129 ? 896 : V[k % 7])));
    const t = f8Quant(x, 2, 130, 'tile');
    expect(t.scales).toEqual([1 / 448, 2, 1 / 448, 2]);
    const b = f8Quant(x, 2, 130, 'block');
    expect(b.scales).toEqual([1 / 448, 2]);
    // 1×32：amax 1 的块 1/448 向上取到 2^−8，最后一块（896 和一个小值）是 2
    const m = f8Quant(x, 2, 130, 'mx');
    expect(m.scales).toEqual([2 ** -8, 2 ** -8, 2 ** -8, 2 ** -8, 2, 2 ** -8, 2 ** -8, 2 ** -8, 2 ** -8, 2]);
    const w = f8Quant(x, 2, 130, 'tensor');
    expect(w.scales).toEqual([2]);
    // 这些值除以 scale 都落在网格上（448、224、112、256、128、64、0.5、0.25、0.125），量化得一点不差
    for (const q of [t, b, m, w]) expect(q.xh).toEqual([...x]);
    // 一个不在网格上的值：1/3 在 γ = 1/448 时是 149.33，[128, 256) 里的间隔是 16，舍到 144
    const o = f8Quant([1 / 3, 1], 1, 2, 'tensor');
    expect([o.xh[0] / o.scales[0], o.xh[1]]).toEqual([144, 1]);
    expect(() => f8Quant([1, 2, 3], 2, 2, 'tile')).toThrow('x must have rows × cols = 4 values, got 3');
    expect(() => f8Quant([1, 2, 3, 4, 5], 2, 2, 'tile')).toThrow('x must have rows × cols = 4 values, got 5');
    expect(() => f8Quant([1], 1, 1, 'col' as F8Gran)).toThrow('the granularity is tensor, tile, block or mx, got col');
  });

  it('the statistics against a second loop written here, at every setting and granularity', () => {
    const SH: Record<F8Gran, readonly [number, number]> = { tensor: [256, 256], tile: [1, 128], block: [128, 128], mx: [1, 32] };
    for (const fi of SETTINGS)
      for (const g of F8_GRANS) {
        const d = direct(fi, SH[g][0], SH[g][1], g === 'mx');
        const s = f8Stats(fi);
        expect([s.by[g].err, s.by[g].zero, s.n], `${fi} ${g}`).toEqual([d.err, d.zero, d.n]);
      }
  });
});

describe('the readouts at every setting', () => {
  it('every number of every setting, as the table (the Python twin reads the same table)', () => {
    expect(SETTINGS.map(line)).toEqual(TABLE);
    for (const fi of SETTINGS) {
      const s = f8Stats(fi);
      expect([s.n, s.gamma, s.by.tensor.scales, s.by.tile.scales, s.by.block.scales, s.by.mx.scales]).toEqual([65280, s.amax / 448, 1, 512, 4, 2048]);
      // 算一次存起来
      expect(f8Stats(fi)).toBe(s);
    }
    // 每个值摊的 scale 位数：32/65536、32/128、32/16384、8/32
    expect(F8_GRANS.map((g) => f8Readouts(0).by[g].bits)).toEqual(['1/2048', '1/4', '1/512', '1/4']);
    expect(() => f8Stats(6)).toThrow('the setting is an integer from 0 to 5, got 6');
  });

  it('from 100 times on the order is per-tensor, 128×128, 1×128, micro-scaling, in both the error and the zeros', () => {
    for (const fi of [2, 3, 4, 5]) {
      const s = f8Stats(fi).by;
      expect([s.tensor.err > s.block.err, s.block.err > s.tile.err, s.tile.err > s.mx.err], `${fi}`).toEqual([true, true, true]);
      expect([s.tensor.zero > s.block.zero, s.block.zero > s.tile.zero, s.tile.zero > s.mx.zero], `${fi}`).toEqual([true, true, true]);
    }
    // 1 倍时四种差不多：都在 2.24% 到 2.27% 之间，各有一个值变成 0
    for (const g of F8_GRANS) expect(f8Stats(0).by[g].err > 0.0224 && f8Stats(0).by[g].err < 0.0227 && f8Stats(0).by[g].zero === 1, g).toBe(true);
    // 每种粒度的误差随倍数只升不降（1 倍时逐张量比 128×128 还小一点，不是最差的）
    for (const g of F8_GRANS) for (const fi of [1, 2, 3, 4, 5]) expect(f8Stats(fi).by[g].err >= f8Stats(fi - 1).by[g].err, `${g} ${fi}`).toBe(true);
  });

  it('the formatters and their ranges, both edges', () => {
    expect([f8Pct(1e-8), f8Pct(1), f8Pct(0.0245), f8Pct(0.000781)]).toEqual(['0.00000100%', '100%', '2.45%', '0.0781%']);
    for (const bad of [0, 9.99e-9, 1.0000001, Number.NaN]) expect(() => f8Pct(bad)).toThrow(`a ratio in [1e-8, 1], got ${bad}`);
    expect([f8P3(1e-6), f8P3(999.4999), f8P3(3.6393), f8P3(0.0041459)]).toEqual(['0.00000100', '999', '3.64', '0.00415']);
    // 999.5 起 toPrecision(3) 写成 1.00e+3
    expect((999.5).toPrecision(3)).toBe('1.00e+3');
    for (const bad of [0, 9.99e-7, 999.5, 1000, Number.NaN]) expect(() => f8P3(bad)).toThrow(`a number in [1e-6, 999.5), got ${bad}`);
    expect([f8Int(0), f8Int(999), f8Int(1000), f8Int(65280), f8Int(100000), f8Int(2 ** 53 - 1)]).toEqual(['0', '999', '1,000', '65,280', '100,000', '9,007,199,254,740,991']);
    for (const bad of [-1, 1.5, 2 ** 53, Number.NaN]) expect(() => f8Int(bad)).toThrow(`a non-negative safe integer, got ${bad}`);
    expect([f8Frac(32, 65536), f8Frac(8, 32), f8Frac(0, 7), f8Frac(6, 3)]).toEqual(['1/2048', '1/4', '0', '2']);
    expect(() => f8Frac(-1, 2)).toThrow('the numerator is a non-negative integer, got -1');
    expect(() => f8Frac(1.5, 2)).toThrow('the numerator is a non-negative integer, got 1.5');
    expect(() => f8Frac(1, 0)).toThrow('the denominator is a positive integer, got 0');
    expect(() => f8Frac(1, 2.5)).toThrow('the denominator is a positive integer, got 2.5');
  });
});

describe('the picture', () => {
  it('the geometry: six groups of four bars, the log axis from 1% to 100%, and their guards', () => {
    expect(F8X).toEqual({ W: 400, H: 200, TITLE_Y: 14, Y0: 26, Y1: 146, X0: 40, GW: 59, BAR_W: 10, BAR_GAP: 2, TICK_Y: 158, NAME_Y: 172, LEGEND_Y: 192, CHIP_W: 10, CHIP_H: 8 });
    // 一档 59 宽，四根条 10 宽、间隔 2，共 46，两边各空 6.5
    expect(SETTINGS.map((i) => F8_GRANS.map((_, j) => f8xBarX(i, j)).join(' '))).toEqual([
      '46.5 58.5 70.5 82.5',
      '105.5 117.5 129.5 141.5',
      '164.5 176.5 188.5 200.5',
      '223.5 235.5 247.5 259.5',
      '282.5 294.5 306.5 318.5',
      '341.5 353.5 365.5 377.5',
    ]);
    expect(SETTINGS.map(f8xLeft)).toEqual([40, 99, 158, 217, 276, 335]);
    expect(SETTINGS.map(f8xMid)).toEqual([69.5, 128.5, 187.5, 246.5, 305.5, 364.5]);
    expect([f8xY(0.01), f8xY(0.1), f8xY(1), f8xY(0.02), f8xY(0.5)]).toEqual([146, 86, 26, 127.94, 44.06]);
    for (const bad of [0.0099999, 1.0000001, Number.NaN]) expect(() => f8xY(bad)).toThrow(`an error in [0.01, 1], got ${bad}`);
    for (const bad of [-1, 6, 0.5]) {
      expect(() => f8xBarX(bad, 0)).toThrow(`the setting is an integer from 0 to 5, got ${bad}`);
      expect(() => f8xLeft(bad)).toThrow(`the setting is an integer from 0 to 5, got ${bad}`);
    }
    for (const bad of [-1, 4, 0.5]) expect(() => f8xBarX(0, bad)).toThrow(`the granularity index is an integer from 0 to 3, got ${bad}`);
    expect([f8xBarX(5, 3), f8xLeft(5)]).toEqual([377.5, 335]);
  });

  it('the whole board, the aria-label, data-f and every readout row at every setting', () => {
    const chipX = [40, 110, 180, 260];
    const gy = (r: number) => Number((146 - (Math.log10(100 * r) / 2) * 120).toFixed(2));
    for (const fi of SETTINGS) {
      const R = ROWS[fi];
      const groups = F8_GRANS.map((g, j) => {
        const bars = SETTINGS.map((i) => {
          const y = gy(+ROWS[i].by[g][0]);
          return `<rect class="f8x__bar f8x__bar--${g}" x="${40 + 59 * i + 6.5 + 12 * j}" y="${y}" width="10" height="${Number((146 - y).toFixed(2))}"></rect>`;
        }).join('');
        return `<g class="f8x__set f8x__set--${g}" data-hl="${g}">${bars}<rect class="f8x__chip f8x__bar--${g}" x="${chipX[j]}" y="184" width="10" height="8"></rect></g>`;
      }).join('');
      const ticks = ['1', '10', '100', '1,000', '10,000', '100,000']
        .map((t, i) => `<text class="f8x__tick${i === fi ? ' f8x__tick--cur' : ''}" x="${69.5 + 59 * i}" y="158" text-anchor="middle">${t}</text>`)
        .join('');
      const names = ['逐张量', '1×128', '128×128', '微缩放 1×32'].map((t, j) => `<text class="f8x__name f8x__pair--${F8_GRANS[j]}" x="${chipX[j] + 14}" y="192">${t}</text>`).join('');
      const scaleOf = { tensor: 'FP32', tile: 'FP32', block: 'FP32', mx: '8 位，2 的幂' } as const;
      const rows = F8_GRANS.map((g) => {
        const [, err, zero, share, scales, bits] = R.by[g];
        return `<p class="f8x__row-read" data-hl="${g}">${F8_NAMES[g]}：${scales}\u00a0个 scale（${scaleOf[g]}），每个值摊 ${bits}\u00a0bit；平均相对误差 <b data-v="${g}">${err}</b>，变成 0 的 <b data-v="${g}-zero">${zero}</b>\u00a0个，占 <b data-v="${g}-share">${share}</b></p>`;
      }).join('');
      const aria = `离群通道乘上 ${R.f}\u00a0倍时，平均相对误差是逐张量 ${R.by.tensor[1]}、1×128 ${R.by.tile[1]}、128×128 ${R.by.block[1]}、微缩放 1×32 ${R.by.mx[1]}；变成 0 的依次是 ${F8_GRANS.map((g) => R.by[g][2]).join('、')}\u00a0个（共 65,280\u00a0个值）；逐张量的 γ = ${R.gamma}`;
      const want =
        `<div class="f8x" data-f="${F8_FS[fi]}"><div class="viz-board"><svg class="viz-svg" viewBox="0 0 400 200" role="img" aria-label="${aria}">` +
        '<text class="f8x__title" x="4" y="14">离群通道以外的值的平均相对误差（纵轴取对数）</text>' +
        `<rect class="f8x__cur" x="${40 + 59 * fi}" y="26" width="59" height="120"></rect>` +
        '<g><line class="f8x__axis" x1="40" y1="146" x2="394" y2="146"></line><text class="f8x__tick" x="36" y="149" text-anchor="end">1%</text></g>' +
        '<g><line class="f8x__grid" x1="40" y1="86" x2="394" y2="86"></line><text class="f8x__tick" x="36" y="89" text-anchor="end">10%</text></g>' +
        '<g><line class="f8x__grid" x1="40" y1="26" x2="394" y2="26"></line><text class="f8x__tick" x="36" y="29" text-anchor="end">100%</text></g>' +
        `${groups}${ticks}<text class="f8x__tick" x="217" y="172" text-anchor="middle">离群通道乘上的倍数（示意）</text><g class="f8x__key">${names}</g></svg></div>` +
        `<div class="f8x__read">${rows}<p class="f8x__row-read">离群通道以外共 <b data-v="n">65,280</b>\u00a0个值；逐张量的 γ = amax/448 = <b data-v="gamma">${R.gamma}</b>，x/γ 的绝对值不超过 2⁻¹⁰（最小的次正规数 2⁻⁹ 的一半）就变成 0</p></div></div>`;
      expect(render(fi), `${fi}`).toBe(want);
    }
  });

  it('the pointer: bars and chips at least 8 wide and high, none overlapping, all inside the board; the band, ticks and names take none of it', () => {
    for (const fi of SETTINGS) {
      const html = render(fi);
      const drawn = [...html.matchAll(/<rect class="(f8x__(?:bar|chip)[^"]*)" x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)">/g)].map((g) => ({ cls: g[1], x: +g[2], y: +g[3], w: +g[4], h: +g[5] }));
      expect(drawn.length).toBe(28);
      for (const a of drawn) expect(a.w >= 8 && a.h >= 8 && a.x >= 0 && a.y >= 0 && a.x + a.w <= 400 && a.y + a.h <= 200, `${fi} ${a.cls} ${a.x}`).toBe(true);
      for (const [i, a] of drawn.entries())
        for (const b of drawn.slice(i + 1)) expect(a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y, `${fi} ${a.x} ${b.x}`).toBe(true);
      // 条都站在 1% 的轴线上；最矮的是 1 倍时的 1×128（2.24%），21.05 高
      for (const a of drawn.filter((d) => d.cls.startsWith('f8x__bar'))) expect(Number((a.y + a.h).toFixed(2))).toBe(146);
      expect(Math.min(...drawn.filter((d) => d.cls.startsWith('f8x__bar')).map((d) => d.h))).toBe(21.05);
      expect(count(html, /data-hl=/g)).toBe(8);
      expect(count(html, /<text /g)).toBe(1 + 3 + 6 + 1 + 4);
      expect(count(html, /f8x__tick--cur/g)).toBe(1);
      expect(html).not.toContain('<!--');
    }
  });

  it('the explorer starts at 1,000 times, with the slider’s label and the note', () => {
    const html = renderToStaticMarkup(<Fp8ScaleExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="FP8 的四种缩放粒度：拖动离群通道的倍数，看离群通道以外的值误差多大、有多少变成 0">');
    expect(html).toContain(
      '<p class="f8x__note">示意：X 是 256 × 256 的激活（token × 通道），每个值是 mulberry32（种子 1）的四个均匀随机数之和减 2，第 20 个通道（从 0 数）乘上滑块的倍数，再按四种粒度各量化一遍。逐张量是整个 X 一个 scale；1×128 是每个 token 每 128 个通道一个（DeepSeek-V3 2412.19437 v2 §3.3.2 给激活的分组）；128×128 是每 128 个 token × 128 个通道一个（DeepSeek-V3 给权重的分组，这里用在同一个 X 上只为比较）；微缩放 1×32 是每个 token 每 32 个通道一个。前三种的 scale γ = amax/448，位数按 FP32 的 32 位记（图里用 64 位浮点算）；微缩放的 scale 照 2506.08027 v2 附录 A.1 把 amax/448 向上取到 2 的幂，存成 8 位的指数。每个值除以它那一块的 scale，就近舍入到 FP8（4 位指数、3 位尾数，最大 448）的值，再乘回这个 scale。条高是离群通道以外 65,280 个值的相对误差的平均，变成 0 的算 100%，都按这些设定精确算出；离群通道自己的误差不在图里。当前的倍数那一档垫着灰底。图里只有量化，没有矩阵乘和累加。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((g) => g[1])).toEqual(['离群通道的倍数']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((g) => g[1])).toEqual(['1,000']);
    expect(html).toContain('<div class="f8x" data-f="1000">');
    expect(html).not.toContain('<!--');
  });

  it('F8_PARAMS: one slider, with every step’s format', () => {
    expect(F8_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(F8_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([['f', '离群通道的倍数', 0, 5, 3]]);
    expect(SETTINGS.map(F8_PARAMS[0].format)).toEqual(['1', '10', '100', '1,000', '10,000', '100,000']);
  });
});
