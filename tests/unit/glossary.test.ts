import { describe, expect, it } from 'vitest';
import {
  buildIndex,
  findAbbreviations,
  findTerms,
  glossaryId,
  pageAbbrs,
  pageTerms,
  proseOf,
  unknownAbbreviations,
} from '../../src/lib/glossary';
import type { GlossaryData } from '../../src/lib/types';

const entry = (term: string) => ({ term, full: 'f', zh: 'z', desc: 'd' });
const data: GlossaryData = {
  entries: [entry('KV'), entry('KV cache'), entry('GQA'), entry('RoPE'), entry('BF16')],
  ignore: ['GB'],
};
const index = buildIndex(data);

describe('findAbbreviations', () => {
  it('finds all-caps words with at least two capital letters', () => {
    expect(findAbbreviations('GQA 和 KV、BF16、FP8')).toEqual(['GQA', 'KV', 'BF16', 'FP8']);
  });
  it('ignores single-capital, mixed-case and embedded words', () => {
    expect(findAbbreviations('H100 A100 RoPE MoE SwiGLU DeepSeek-V2 Q K V')).toEqual([]);
  });
  it('splits on CJK text and hyphens', () => {
    expect(findAbbreviations('用GQA的 MLA-style')).toEqual(['GQA', 'MLA']);
  });
});

describe('proseOf', () => {
  const abbr = (md: string) => findAbbreviations(proseOf(md));
  it('drops fenced and inline code', () => {
    expect(abbr('```py\nNUM_HEADS = 8\n```\n看 `CUDA_HOME`')).toEqual([]);
  });
  it('drops tilde fences too', () => {
    expect(abbr('~~~py\nNUM_HEADS = 8\n~~~\nGQA')).toEqual(['GQA']);
  });
  it('drops inline and display math', () => {
    expect(abbr('$\\text{KV}$ 与\n$$\n\\mathrm{FFN}\n$$')).toEqual([]);
  });
  it('keeps link text but drops the URL', () => {
    expect(abbr('[GQA 论文](https://x.org/ABC)')).toEqual(['GQA']);
  });
  it('drops MDX import lines and JSX tags but keeps text between tags', () => {
    expect(abbr("import Callout from '@/x';\n<Callout title=\"TP 注意\">GQA 很常用</Callout>")).toEqual(['GQA']);
  });
  it('drops HTML and MDX comments', () => {
    expect(abbr('<!-- FIXME -->{/* TODO */}正文')).toEqual([]);
  });
});

describe('findTerms', () => {
  it('returns glossary terms in order of first appearance, once each', () => {
    expect(findTerms('GQA 比 KV cache 小，GQA 与 KV', index)).toEqual(['GQA', 'KV cache', 'KV']);
  });
  it('is case-sensitive and respects word boundaries', () => {
    expect(findTerms('gqa rope GQAs xKV', index)).toEqual([]);
    expect(findTerms('RoPE 与 BF16', index)).toEqual(['RoPE', 'BF16']);
  });
  it('returns nothing for an empty glossary', () => {
    const empty = buildIndex({ entries: [], ignore: [] });
    expect(empty.pattern).toBeNull();
    expect(findTerms('GQA', empty)).toEqual([]);
  });
});

describe('unknownAbbreviations', () => {
  it('lists abbreviations missing from both the glossary and the ignore list, once each', () => {
    expect(unknownAbbreviations('GQA、TP、GB、TP、SFT', index)).toEqual(['TP', 'SFT']);
  });
});

describe('glossaryId', () => {
  it('builds a lowercase id usable as an element id and anchor name', () => {
    expect(glossaryId('BF16')).toBe('gl-bf16');
    expect(glossaryId('RoPE')).toBe('gl-rope');
    expect(glossaryId('KV cache')).toBe('gl-kv-cache');
  });
});

describe('pageTerms', () => {
  it('lists terms across page texts in order of first appearance, skipping code and math', () => {
    const texts = ['MHA / GQA', '用 `RoPE` 和 $KV$', 'KV cache 与 BF16，GQA'];
    const idx = buildIndex({ entries: [entry('MHA'), entry('GQA'), entry('RoPE'), entry('KV cache'), entry('BF16')], ignore: [] });
    expect(pageTerms(texts, [], idx)).toEqual(['MHA', 'GQA', 'KV cache', 'BF16']);
  });
  it('appends marked terms the text scan missed, ignoring unknown ones', () => {
    expect(pageTerms(['GQA'], ['RoPE', 'GQA', 'NOPE'], index)).toEqual(['GQA', 'RoPE']);
  });
});

describe('pageAbbrs', () => {
  const idx = buildIndex({
    entries: [entry('GQA'), { ...entry('MHA'), topic: 'attention-variants' }, { ...entry('TP'), topic: 'parallelism' }],
    ignore: [],
  });
  const link = (id: string) => ({ title: `标题 ${id}`, href: `/x/${id}/` });
  it('adds the popover id and a topic link only when the topic is another page', () => {
    expect(pageAbbrs(['GQA', 'MHA', 'TP'], idx, 'attention-variants', link)).toEqual([
      { ...entry('GQA'), id: 'gl-gqa', href: undefined, topicTitle: undefined },
      { ...entry('MHA'), topic: 'attention-variants', id: 'gl-mha', href: undefined, topicTitle: undefined },
      { ...entry('TP'), topic: 'parallelism', id: 'gl-tp', href: '/x/parallelism/', topicTitle: '标题 parallelism' },
    ]);
  });
});
