import { describe, expect, it } from 'vitest';
import { LLAMA2_7B, LLAMA32_1B, LLAMA3_8B, countParams } from '../../src/lib/param-count';
import { fmtK, fmtSci, matmulParams, pfConfig, swigluHidden, trainFlopsPerToken } from '../../src/lib/train-flops';

describe('trainFlopsPerToken', () => {
  it('Llama 2 7B at T = 4096: 6·N_mm = 3.96×10¹⁰ plus 12·L·T·d = 6.44×10⁹ for QKᵀ and AV', () => {
    expect(matmulParams(LLAMA2_7B)).toBe(6_607_077_376);
    const f = trainFlopsPerToken(LLAMA2_7B, 4096);
    expect(f.dense).toBe(39_642_464_256);
    expect(f.attn).toBe(6_442_450_944);
    expect(f.total).toBe(46_084_915_200);
    expect(f.attn / f.total).toBeCloseTo(0.1398, 4);
  });

  it('N_mm leaves out the input embedding but keeps the output matrix, tied or not', () => {
    const p = countParams(LLAMA3_8B);
    expect(matmulParams(LLAMA3_8B)).toBe(p.total - p.embed - p.norm);
    // 共享时输出矩阵不另占参数，但前向照样要乘
    expect(matmulParams(LLAMA32_1B)).toBe(countParams(LLAMA32_1B).total - countParams(LLAMA32_1B).norm);
  });

  it('the attention term over the dense term is about T/(6d) when N_mm ≈ 12Ld²', () => {
    const c = { ...LLAMA2_7B, vocab: 0, dFf: (8 * 4096) / 3 };
    for (const T of [1024, 4096, 32768]) {
      const f = trainFlopsPerToken(c, T);
      expect(f.attn / f.dense).toBeCloseTo(T / (6 * 4096), 10);
    }
  });
});

describe('swigluHidden and the explorer config', () => {
  it('reproduces the Llama hidden sizes: 11008, 14336, 28672', () => {
    expect(swigluHidden(4096, 256)).toBe(11008);
    expect(swigluHidden(4096, 1024, 1.3)).toBe(14336);
    expect(swigluHidden(8192, 4096, 1.3)).toBe(28672);
  });

  it('the default sliders are Llama 3 8B and moving three of them gives Llama 2 7B', () => {
    const l3 = pfConfig({ d: 2, layers: 32, v: 2, kv: 1, ffn: 2 });
    expect(countParams(l3).total).toBe(8_030_261_248);
    const l2 = pfConfig({ d: 2, layers: 32, v: 0, kv: 2, ffn: 1 });
    expect(countParams(l2).total).toBe(6_738_415_616);
    expect(pfConfig({ d: 0, layers: 8, v: 0, kv: 2, ffn: 0 })).toMatchObject({ heads: 8, kvHeads: 8, dFf: 4096, gated: false });
  });

  it('formats FLOPs and sequence lengths', () => {
    expect(fmtSci(46_084_915_200)).toBe('4.61×10¹⁰');
    expect(fmtSci(6_442_450_944)).toBe('6.44×10⁹');
    expect(fmtSci(9.996e9)).toBe('1.00×10¹⁰');
    expect(fmtK(13)).toBe('8K');
    expect(fmtK(17)).toBe('128K');
  });
});
