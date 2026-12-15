import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ParamsFlopsExplorer from '../../src/components/viz/ParamsFlopsExplorer';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('ParamsFlopsExplorer', () => {
  it('starts at Llama 3 8B with T = 8K: 80.30 亿 parameters, 5.79×10¹⁰ FLOPs per token, 22.2% in QKᵀ and AV', () => {
    const out = renderToStaticMarkup(<ParamsFlopsExplorer />);
    expect(out).toContain('参数 <b data-v="params">80.30 亿</b>');
    expect(out).toContain('FFN 隐藏维度 <b data-v="dff">14336</b>');
    expect(out).toContain('训练每个 token <b data-v="flops">5.79×10¹⁰</b> FLOPs');
    expect(out).toContain('占 <b data-v="ctx">22.2%</b>');
    expect(count(out, /class="pfx__row"/g)).toBe(6);
    // 联动 key：两个词表矩阵、attention、FFN 的参数，以及 QKᵀ 和 AV 的 FLOPs
    expect(count(out, /data-hl="embed"/g)).toBe(2);
    for (const key of ['attn', 'ffn', 'ctx']) expect(count(out, new RegExp(`data-hl="${key}"`, 'g'))).toBe(1);
    expect(count(out, /type="range"/g)).toBe(6);
  });
});
