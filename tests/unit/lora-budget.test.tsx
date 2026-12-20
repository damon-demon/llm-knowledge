import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import LoraExplorer, { LoraPlot } from '../../src/components/viz/LoraExplorer';
import {
  BYTES_FROZEN,
  BYTES_TRAIN,
  LR_MODULES,
  LR_ON_INIT,
  LR_R_INIT,
  LR_RANKS,
  LOX,
  lrFlopsRatio,
  lrFmtInt,
  lrLinearParams,
  lrMemFull,
  lrMemLora,
  lrParams,
  lrReadouts,
  lrShapes,
  lrTrainable,
  loxRowY,
  loxX,
} from '../../src/lib/lora-budget';
import { LLAMA3_8B, LLAMA32_1B, attnParamsPerLayer, countParams, ffnParamsPerLayer } from '../../src/lib/param-count';
import { matmulParams } from '../../src/lib/train-flops';

const ALL = LR_MODULES.map(() => true);
const NONE = LR_MODULES.map(() => false);
const only = (...names: string[]) => LR_MODULES.map((m) => names.includes(m));
const render = (on: readonly boolean[], r: number) => renderToStaticMarkup(<LoraPlot on={on} r={r} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const KEYS = ['params', 'share', 'file', 'full', 'lora', 'flops'] as const;
const readouts = (html: string) => KEYS.map((key) => v(html, key));
const TOTAL = 8_030_261_248;

/** 所有 2^7 种开关 */
function allSwitches(): boolean[][] {
  return Array.from({ length: 1 << LR_MODULES.length }, (_, m) => LR_MODULES.map((_, i) => ((m >> i) & 1) === 1));
}

describe('the shapes and the counts', () => {
  it('Llama 3 8B has seven linear layers per layer, written d_out × d_in; K and V are 1024 wide because of GQA', () => {
    expect(lrShapes(LLAMA3_8B).map((m) => [m.name, m.dOut, m.dIn])).toEqual([
      ['q_proj', 4096, 4096],
      ['k_proj', 1024, 4096],
      ['v_proj', 1024, 4096],
      ['o_proj', 4096, 4096],
      ['gate_proj', 14336, 4096],
      ['up_proj', 14336, 4096],
      ['down_proj', 4096, 14336],
    ]);
    // 和 params-flops 那一页的数一致：每层 attention 41,943,040、FFN 176,160,768，32 层 6,979,321,856，总数 8,030,261,248
    expect(lrLinearParams(LLAMA3_8B)).toBe(32 * (attnParamsPerLayer(LLAMA3_8B) + ffnParamsPerLayer(LLAMA3_8B)));
    expect(lrLinearParams(LLAMA3_8B)).toBe(6_979_321_856);
    expect(countParams(LLAMA3_8B).total).toBe(TOTAL);
    expect(() => lrShapes({ ...LLAMA3_8B, gated: false })).toThrow('lrShapes expects a gated (SwiGLU) FFN with gate, up and down projections');
  });

  it('a rank-r LoRA on a d_out × d_in matrix has r(d_in + d_out) parameters: 8192r for q_proj, 5120r for k_proj, 18432r for gate_proj', () => {
    const per = lrShapes(LLAMA3_8B).map((m) => lrParams(m.dIn, m.dOut, 1));
    expect(per).toEqual([8192, 5120, 5120, 8192, 18432, 18432, 18432]);
    expect(per.reduce((a, b) => a + b)).toBe(81_920);
    for (const r of LR_RANKS) expect(lrTrainable(LLAMA3_8B, ALL, r)).toBe(32 * 81_920 * r);
    expect(lrTrainable(LLAMA3_8B, ALL, 16)).toBe(41_943_040);
    // q_proj 和 v_proj、r = 8：(8192 + 5120) × 8 × 32；把 v_proj 当成 4096 × 4096（忘了 GQA）会是 4,194,304
    expect(lrTrainable(LLAMA3_8B, LR_ON_INIT, 8)).toBe(3_407_872);
    expect(lrTrainable(LLAMA3_8B, NONE, 8)).toBe(0);
    // 换一个模型（Llama 3.2 1B：d = 2048、16 层、FFN 8192）也一样按形状算
    expect(lrTrainable(LLAMA32_1B, ALL, 16)).toBe(16 * 16 * (2 * (2048 + 2048) + 2 * (2048 + 512) + 3 * (2048 + 8192)));
    for (const bad of [0, 1.5, -2]) expect(() => lrParams(4096, 4096, bad), String(bad)).toThrow(`rank r = ${bad} must be a positive integer`);
    expect(() => lrTrainable(LLAMA3_8B, [true, true], 8)).toThrow('expected 7 switches, got 2');
    expect(() => lrTrainable(LLAMA3_8B, [...NONE, true], 8)).toThrow('expected 7 switches, got 8');
  });
});

describe('memory and FLOPs', () => {
  it('full fine-tuning keeps 16 bytes per parameter; LoRA keeps 2 for the frozen model and 16 for A and B', () => {
    expect(BYTES_TRAIN).toBe(16);
    expect(BYTES_FROZEN).toBe(2);
    expect(lrMemFull(LLAMA3_8B)).toBe(128_484_179_968);
    expect(lrMemLora(LLAMA3_8B, 0)).toBe(16_060_522_496);
    expect(lrMemLora(LLAMA3_8B, 41_943_040)).toBe(16_060_522_496 + 671_088_640);
    // 冻结的权重不要梯度和优化器状态：按 16 字节算就和全量微调一样大了
    expect(lrMemLora(LLAMA3_8B, 41_943_040)).toBeLessThan(lrMemFull(LLAMA3_8B) / 7);
  });

  it('training FLOPs: 6 N_mm for full fine-tuning, 4 N_mm plus 6 per LoRA parameter, so 2/3 without LoRA', () => {
    const mm = matmulParams(LLAMA3_8B);
    expect(mm).toBe(32 * 218_103_808 + 525_336_576);
    expect(mm).toBe(7_504_658_432);
    expect(lrFlopsRatio(LLAMA3_8B, 0)).toBe((4 * mm) / (6 * mm));
    expect(lrFlopsRatio(LLAMA3_8B, 41_943_040)).toBe((4 * mm + 6 * 41_943_040) / (6 * mm));
    expect(100 * lrFlopsRatio(LLAMA3_8B, 41_943_040)).toBeCloseTo(67.226, 3);
  });

  it('the readouts at the start, at r = 16 on all seven, at the ends of the rank slider and with nothing switched on', () => {
    expect(Object.values(lrReadouts(LR_ON_INIT, 8))).toEqual(['3,407,872', '0.042%', '6.8 MB', '128.5 GB', '16.1 GB', '66.7%']);
    expect(Object.values(lrReadouts(ALL, 16))).toEqual(['41,943,040', '0.52%', '83.9 MB', '128.5 GB', '16.7 GB', '67.2%']);
    expect(Object.values(lrReadouts(ALL, 256))).toEqual(['671,088,640', '8.4%', '1342.2 MB', '128.5 GB', '26.8 GB', '75.6%']);
    expect(Object.values(lrReadouts(ALL, 32))).toEqual(['83,886,080', '1.0%', '167.8 MB', '128.5 GB', '17.4 GB', '67.8%']);
    expect(Object.values(lrReadouts(only('q_proj'), 1))).toEqual(['262,144', '0.0033%', '0.5 MB', '128.5 GB', '16.1 GB', '66.7%']);
    expect(Object.values(lrReadouts(NONE, 8))).toEqual(['0', '0%', '0.0 MB', '128.5 GB', '16.1 GB', '66.7%']);
    // 换一个模型：Llama 3.2 1B 的输出矩阵和嵌入共用（tied），总数 1,235,814,400 里只算一份；占比过了 10% 写成 15%，没有多余的小数点
    expect(countParams(LLAMA32_1B).total).toBe(1_235_814_400);
    expect(Object.values(lrReadouts(LR_ON_INIT, 8, LLAMA32_1B))).toEqual(['851,968', '0.069%', '1.7 MB', '19.8 GB', '2.5 GB', '66.7%']);
    expect(Object.values(lrReadouts(ALL, 256, LLAMA32_1B))).toEqual(['180,355,072', '15%', '360.7 MB', '19.8 GB', '5.4 GB', '81.3%']);
    expect(lrFmtInt(1234567)).toBe('1,234,567');
    expect(lrFmtInt(999)).toBe('999');
  });

  it('no readout of the 1152 slider positions lies near a rounding midpoint', () => {
    const total = countParams(LLAMA3_8B).total;
    const near = (x: number, digits: number) => {
      const s = x * 10 ** digits;
      return Math.abs(s - Math.floor(s) - 0.5) < 1e-6;
    };
    for (const on of allSwitches())
      for (const r of LR_RANKS) {
        const n = lrTrainable(LLAMA3_8B, on, r);
        if (n > 0) {
          const pct = (100 * n) / total;
          const e = Math.floor(Math.log10(pct));
          expect(near(pct, 1 - e), `share ${on} ${r}`).toBe(false);
        }
        expect(near((2 * n) / 1e6, 1), `file ${on} ${r}`).toBe(false);
        expect(near(lrMemLora(LLAMA3_8B, n) / 1e9, 1), `mem ${on} ${r}`).toBe(false);
        expect(near(100 * lrFlopsRatio(LLAMA3_8B, n), 1), `flops ${on} ${r}`).toBe(false);
      }
  });
});

describe('the plot', () => {
  it('seven module rows and the whole model, a hollow dot for the matrix and a filled dot for LoRA on a log axis from 10³ to 10¹⁰', () => {
    const html = render(LR_ON_INIT, 8);
    expect([...html.matchAll(/class="lox__label[^"]*"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual([...LR_MODULES, '整个模型']);
    expect(count(html, /class="lox__full"/g)).toBe(8);
    expect(count(html, /class="lox__lora"/g)).toBe(2 + 1);
    expect(count(html, /class="lox__mod lox__mod--off"/g)).toBe(5);
    // q_proj：整个矩阵 16,777,216 在 log₁₀ = 7.22 处，LoRA 65,536 在 4.82 处
    expect(loxX(16_777_216)).toBe(Number((LOX.X0 + ((Math.log10(16_777_216) - 3) / 7) * (LOX.X1 - LOX.X0)).toFixed(2)));
    expect(loxX(1000)).toBe(LOX.X0);
    expect(loxX(1e10)).toBe(LOX.X1);
    expect(() => loxX(999)).toThrow('value 999 is outside the axis');
    expect(() => loxX(1.1e10)).toThrow('value 11000000000 is outside the axis');
    const q = /data-mod="q_proj">.*?<\/g><\/g>/.exec(html)![0];
    expect(q).toContain(`cx="${loxX(16_777_216)}"`);
    expect(q).toContain(`cx="${loxX(65_536)}"`);
    expect(q).toContain('data-n="65536"');
    const k = /data-mod="k_proj">.*?<\/g>/.exec(html)![0];
    expect(k).toContain(`cx="${loxX(4_194_304)}"`);
    expect(k).not.toContain('lox__lora');
    // 位置：q_proj 在第 0 行（y = 39），down_proj 在第 6 行（y = 147）；两行对调时个数不变，这两条会失败
    expect(q).toContain(`cx="${loxX(16_777_216)}" cy="39"`);
    expect(q).not.toContain('cy="147"');
    const down = /data-mod="down_proj">.*?<\/g>/.exec(html)![0];
    expect(down).toContain(`cx="${loxX(58_720_256)}" cy="147"`);
    // 整个模型一行：空心点是总参数，实心点是可训练参数的总数
    expect(html).toContain(`cx="${loxX(TOTAL)}"`);
    expect(html).toContain(`data-n="3407872"`);
    expect(html).toContain(`cx="${loxX(3_407_872)}"`);
    // 哪个点是哪个：整个模型一行（y = 173）的空心点在总参数、实心点在可训练参数，图例的空心点是整个矩阵、实心点是 LoRA，模块名在点的下方 3.5 处；对调或挪动时个数不变，这几条会失败
    const total = /lox__mod--total">.*?<\/g><\/g>/.exec(html)![0];
    expect(total).toContain(`class="lox__full" cx="${loxX(TOTAL)}" cy="173"`);
    expect(total).toContain(`class="lox__lora" cx="${loxX(3_407_872)}" cy="173"`);
    expect(html).toMatch(/class="lox__full lox__dead" cx="8"[^>]*><\/circle><text[^>]*>整个矩阵/);
    expect(html).toMatch(/class="lox__lora lox__dead" cx="196"[^>]*><\/circle><text[^>]*>LoRA 的 A 和 B</);
    expect(html).toContain('<text class="lox__label" x="4" y="42.5">q_proj</text>');
    expect(html).not.toContain('<!--');
    expect([...html.matchAll(/class="lox__tick"[^>]*>(10[^<]*)</g)].map((m) => m[1])).toEqual(['10³', '10⁴', '10⁵', '10⁶', '10⁷', '10⁸', '10⁹', '10¹⁰']);
    expect(html).toContain('横轴是参数个数（对数），每格 10 倍');
    expect(loxRowY(0)).toBe(39);
    expect(loxRowY(6)).toBe(147);
    expect(loxRowY(7)).toBe(173);
    expect(() => loxRowY(8)).toThrow('row 8 out of range');
  });

  it('every dot on the axis at every rank: the largest LoRA (gate_proj at r = 256) stays left of its matrix, the smallest (k_proj at r = 1) right of 10³', () => {
    for (const r of LR_RANKS)
      for (const m of lrShapes(LLAMA3_8B)) expect(loxX(lrParams(m.dIn, m.dOut, r)), `${m.name} ${r}`).toBeLessThan(loxX(m.dIn * m.dOut));
    expect(loxX(5120)).toBeGreaterThan(LOX.X0);
    expect(loxX(lrTrainable(LLAMA3_8B, ALL, 256))).toBeLessThan(loxX(TOTAL));
  });

  it('the params key is on each filled dot and the first readout, mem and flops on their readouts; nothing on the file size', () => {
    for (const [on, r, dots] of [
      [LR_ON_INIT, 8, 3],
      [ALL, 256, 8],
      [NONE, 8, 0],
    ] as const) {
      const html = render(on, r);
      expect(count(html, /data-hl="params"/g), `${on} ${r}`).toBe(dots + 1);
      expect(count(html, /class="lox__hit"/g)).toBe(dots);
      expect(count(html, /data-hl="mem"/g)).toBe(1);
      expect(count(html, /data-hl="flops"/g)).toBe(1);
      expect(count(html, /data-hl=/g)).toBe(dots + 3);
    }
    const html = render(ALL, 16);
    expect(readouts(html)).toEqual(['41,943,040', '0.52%', '83.9 MB', '128.5 GB', '16.7 GB', '67.2%']);
    expect(html).toContain('（整个模型 16.1 GB）');
    // 读数的 key 挂在各自那一行：mem 是显存，flops 是 FLOPs；两行对调 key 时个数不变，这两条会失败
    expect(html).toMatch(/<p class="lox__row" data-hl="mem">显存（不含激活）/);
    expect(html).toMatch(/<p class="lox__row" data-hl="flops">每个 token 的训练 FLOPs/);
    expect(html).toMatch(/<p class="lox__row" data-hl="params">可训练参数：/);
    expect(html).toMatch(/<p class="lox__row">A 和 B 存成 BF16：/);
    expect(html).toContain('data-r="16"');
    expect(html).toContain(`data-on="${LR_MODULES.join(',')}"`);
    expect(render(NONE, 8)).toContain('data-on=""');
    expect(render(NONE, 8)).toContain('秩 r = 8，没有给任何矩阵加 LoRA：');
  });

  it('the explorer starts at r = 8 with q_proj and v_proj on, with the rank slider first and one switch per module', () => {
    const html = renderToStaticMarkup(<LoraExplorer />);
    expect(LR_RANKS[LR_R_INIT]).toBe(8);
    expect(html).toContain('data-r="8"');
    expect(html).toContain('data-on="q_proj,v_proj"');
    expect([...html.matchAll(/class="viz-slider__label"><span>([^<]*)</g)].map((m) => m[1])).toEqual(['秩 r', ...LR_MODULES]);
    expect([...html.matchAll(/aria-valuetext="([^"]*)"/g)].map((m) => m[1])).toEqual(['8', '开', '关', '开', '关', '关', '关', '关']);
    expect(readouts(html)).toEqual(['3,407,872', '0.042%', '6.8 MB', '128.5 GB', '16.1 GB', '66.7%']);
    expect(html).toContain('示意，不含激活：');
  });
});
