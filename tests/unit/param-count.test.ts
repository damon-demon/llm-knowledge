import { describe, expect, it } from 'vitest';
import {
  GPT2,
  GPT2_MEDIUM,
  LLAMA2_7B,
  LLAMA32_1B,
  LLAMA3_8B,
  QWEN25_05B,
  attnParamsPerLayer,
  countParams,
  embedShare,
  ffnParamsPerLayer,
  fmtYi,
  pct1,
} from '../../src/lib/param-count';

describe('countParams', () => {
  it('matches the safetensors totals on Hugging Face for six public models', () => {
    // GPT-2 的 safetensors 总数里还有每层一个 1024×1024 的 attention mask 缓冲区，不是参数：137,022,720 − 12 × 1024² = 124,439,808
    expect(countParams(GPT2).total).toBe(124_439_808);
    expect(countParams(GPT2_MEDIUM).total).toBe(354_823_168);
    // Llama 2 7B 的 safetensors 另有 2048 个 F32 的 RoPE 缓冲区
    expect(countParams(LLAMA2_7B).total).toBe(6_738_415_616);
    expect(countParams(LLAMA3_8B).total).toBe(8_030_261_248);
    expect(countParams(LLAMA32_1B).total).toBe(1_235_814_400);
    expect(countParams(QWEN25_05B).total).toBe(494_032_768);
  });

  it('a Llama layer is about 12d² with MHA and 13d² with Llama 3 8B GQA and a 14336 FFN', () => {
    const d2 = 4096 ** 2;
    expect(attnParamsPerLayer(LLAMA2_7B) / d2).toBe(4);
    expect(attnParamsPerLayer(LLAMA3_8B) / d2).toBe(2.5);
    expect(ffnParamsPerLayer(LLAMA3_8B) / d2).toBe(10.5);
    expect((attnParamsPerLayer(LLAMA3_8B) + ffnParamsPerLayer(LLAMA3_8B)) / d2).toBe(13);
  });

  it('biases: GPT-2 has them on every linear layer, Qwen2.5 only on Q, K and V', () => {
    expect(attnParamsPerLayer(GPT2)).toBe(4 * 768 ** 2 + 4 * 768);
    expect(ffnParamsPerLayer(GPT2)).toBe(2 * 768 * 3072 + 3072 + 768);
    expect(attnParamsPerLayer(QWEN25_05B)).toBe(2 * 896 * 896 + 2 * 896 * 128 + 896 + 256);
  });

  it('tying removes exactly V·d parameters and the output head', () => {
    const untied = { ...LLAMA32_1B, tied: false };
    expect(countParams(LLAMA32_1B).head).toBe(0);
    expect(countParams(untied).head).toBe(128256 * 2048);
    expect(countParams(untied).total - countParams(LLAMA32_1B).total).toBe(262_668_288);
    expect(countParams(untied).total).toBe(1_498_482_688);
  });

  it('embedding shares: 21.3% tied and 35.1% untied for Llama 3.2 1B, 13.1% for Llama 3 8B, 27.6% for Qwen2.5-0.5B', () => {
    expect(pct1(embedShare(LLAMA32_1B))).toBe('21.3%');
    expect(pct1(embedShare({ ...LLAMA32_1B, tied: false }))).toBe('35.1%');
    expect(pct1(embedShare(LLAMA3_8B))).toBe('13.1%');
    expect(pct1(embedShare({ ...LLAMA3_8B, tied: true }))).toBe('7.0%');
    expect(pct1(embedShare(QWEN25_05B))).toBe('27.6%');
    expect(fmtYi(1_235_814_400)).toBe('12.36 亿');
  });
});
