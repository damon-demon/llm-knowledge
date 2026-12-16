import { describe, expect, it } from 'vitest';
import { checkContent, checkGlossary, folderOf } from '../../src/lib/content-checks';
import type { GlossaryData } from '../../src/lib/types';
import { makeModule, makeQuestion, makeTopic } from './fixtures';

const today = new Date(2026, 11, 14); // 本地时间 2026-12-14

describe('folderOf', () => {
  it('returns the parent folder name of a topic file', () => {
    expect(folderOf('src/content/topics/transformer/attention-variants.mdx')).toBe('transformer');
  });
  it('returns empty string when path is missing', () => {
    expect(folderOf(undefined)).toBe('');
  });
});

describe('checkContent', () => {
  it('accepts valid content', () => {
    expect(checkContent({ modules: [makeModule()], topics: [makeTopic()], today })).toEqual([]);
  });

  it('rejects duplicate module ids and reserved ids', () => {
    const errors = checkContent({
      modules: [makeModule(), makeModule(), makeModule({ id: 'quiz' })],
      topics: [],
      today,
    });
    expect(errors).toContain('module "transformer": duplicate id');
    expect(errors).toContain('module "quiz": id is reserved');
  });

  it('rejects unknown module and folder mismatch', () => {
    const errors = checkContent({
      modules: [makeModule()],
      topics: [makeTopic({ module: 'nope', folder: 'transformer' })],
      today,
    });
    expect(errors).toContain('topic "attention-variants": module "nope" does not exist');
    expect(errors).toContain('topic "attention-variants": file is in folder "transformer" but module is "nope"');
  });

  it('rejects missing or self related topics', () => {
    const errors = checkContent({
      modules: [makeModule()],
      topics: [makeTopic({ related: ['attention-variants', 'rope'] })],
      today,
    });
    expect(errors).toContain('topic "attention-variants": related contains itself');
    expect(errors).toContain('topic "attention-variants": related topic "rope" does not exist');
  });

  it('rejects related links that the other topic does not return', () => {
    const qs = (p: string) => [1, 2, 3].map((i) => makeQuestion({ id: `${p}-${i}` }));
    const a = makeTopic({ id: 'a', questions: qs('a'), related: ['b', 'c'] });
    const b = makeTopic({ id: 'b', questions: qs('b'), related: ['a'] });
    const c = makeTopic({ id: 'c', questions: qs('c'), related: [] });
    const errors = checkContent({ modules: [makeModule()], topics: [a, b, c], today });
    expect(errors).toEqual(['topic "a": related topic "c" does not link back — add "a" to its related']);
  });

  it('rejects question ids reused across topics', () => {
    const a = makeTopic({ id: 'a', questions: [makeQuestion({ id: 'dup' }), makeQuestion({ id: 'a2' }), makeQuestion({ id: 'a3' })] });
    const b = makeTopic({ id: 'b', questions: [makeQuestion({ id: 'dup' }), makeQuestion({ id: 'b2' }), makeQuestion({ id: 'b3' })] });
    const errors = checkContent({ modules: [makeModule()], topics: [a, b], today });
    expect(errors).toContain('topic "b": question id "dup" already used in topic "a"');
  });

  it('rejects reserved topic ids', () => {
    const errors = checkContent({ modules: [makeModule()], topics: [makeTopic({ id: 'search' })], today });
    expect(errors).toContain('topic "search": id is reserved');
  });

  it('rejects updated dates in the future but accepts today', () => {
    const ok = checkContent({ modules: [makeModule()], topics: [makeTopic({ updated: new Date('2026-12-14T00:00:00Z') })], today });
    expect(ok).toEqual([]);
    const bad = checkContent({ modules: [makeModule()], topics: [makeTopic({ updated: new Date('2026-12-15T00:00:00Z') })], today });
    expect(bad).toContain('topic "attention-variants": updated date 2026-12-15 is in the future');
  });

  it('rejects $ math and backticks in plain-text fields (title, summary, stats labels, glossary fields)', () => {
    const run = (o: Parameters<typeof makeTopic>[0]) => checkContent({ modules: [makeModule()], topics: [makeTopic(o)], today });
    expect(run({ summary: '选 $k$ 个 expert' })).toEqual([
      'topic "attention-variants": summary is plain text — no $ math or backticks (they show literally on the page, cards and meta description)',
    ]);
    expect(run({ stats: [{ value: '8', label: '用 `top_k` 选' }] })).toEqual([
      'topic "attention-variants": stats[0].label is plain text — no $ math or backticks (they show literally on the page, cards and meta description)',
    ]);
    expect(run({ title: 'MoE $E$' })).toEqual([
      'topic "attention-variants": title is plain text — no $ math or backticks (they show literally on the page, cards and meta description)',
    ]);
    expect(run({ stats: [{ value: '$k$', label: '普通标签' }] })).toEqual([
      'topic "attention-variants": stats[0].value is plain text — no $ math or backticks (they show literally on the page, cards and meta description)',
    ]);
    expect(run({ summary: '选几个 expert，没有数学', stats: [{ value: '8', label: '普通标签' }] })).toEqual([]);
    const g = (desc: string): GlossaryData => ({ entries: [{ term: 'MHA', full: 'full', zh: '中文', desc }], ignore: [] });
    expect(checkGlossary(g('选 $k$ 个'), [makeTopic({ title: 'MHA' })])).toEqual([
      'glossary "MHA": desc is plain text — no $ math or backticks (they show literally in the popover and the glossary list)',
    ]);
    expect(checkGlossary(g('选几个'), [makeTopic({ title: 'MHA' })])).toEqual([]);
  });
});

describe('checkGlossary', () => {
  const entry = (term: string, extra: Partial<GlossaryData['entries'][number]> = {}) => ({
    term,
    full: 'full',
    zh: '中文',
    desc: '解释',
    ...extra,
  });
  // makeTopic 的标题是 'MHA / MQA / GQA / MLA'
  const glossary = (extra: GlossaryData['entries'] = [], ignore: string[] = []): GlossaryData => ({
    entries: [entry('MHA', { topic: 'attention-variants' }), entry('MQA'), entry('GQA'), entry('MLA'), ...extra],
    ignore,
  });

  it('accepts a valid glossary and fully covered content', () => {
    expect(checkGlossary(glossary(), [makeTopic()])).toEqual([]);
  });

  it('reports an unknown abbreviation in the body once, with the topic id', () => {
    const t = makeTopic({ body: '## 直觉\n\nTP 和 TP' });
    expect(checkGlossary(glossary(), [t])).toEqual([
      'topic "attention-variants": abbreviation "TP" is not in the glossary — add it to entries in src/data/glossary.ts, or to ignore if it needs no explanation (code and math are not checked)',
    ]);
  });

  it('scans summary, stats labels, key points, questions and answers', () => {
    const t = makeTopic({
      summary: 'AAA',
      stats: [{ value: '1/H', label: 'BBB' }],
      keyPoints: ['CCC', 'b', 'c'],
      questions: [
        makeQuestion({ id: 'q-1', q: 'DDD？' }),
        makeQuestion({ id: 'q-2', a: 'EEE' }),
        makeQuestion({ id: 'q-3' }),
      ],
    });
    const unknown = checkGlossary(glossary(), [t]).map((e) => /"([A-Z]+)" is not/.exec(e)?.[1]);
    expect(unknown).toEqual(['AAA', 'BBB', 'CCC', 'DDD', 'EEE']);
  });

  it('skips code, math, ignored words and paper titles', () => {
    const t = makeTopic({
      body: '```py\nNUM_HEADS = 8\n```\n\n`CUDA` 与 $\\text{FFN}$，显存 80 GB',
      papers: [{ title: 'XYZ: A Paper', year: 2024 }],
    });
    expect(checkGlossary(glossary([], ['GB']), [t])).toEqual([]);
  });

  it('validates the glossary itself', () => {
    const bad = glossary(
      [
        entry('MHA'),
        entry('KV cache'),
        entry('KV-cache'),
        entry('TP', { zh: ' ' }),
        entry('SFT', { topic: 'nope' }),
        entry('GB'),
      ],
      ['GB'],
    );
    expect(checkGlossary(bad, [makeTopic()])).toEqual([
      'glossary "MHA": duplicate term',
      'glossary "KV-cache": id "gl-kv-cache" collides with "KV cache"',
      'glossary "TP": zh is empty',
      'glossary "SFT": topic "nope" does not exist',
      'glossary "GB": also listed in ignore',
    ]);
  });
});

describe('checkContent: paper links', () => {
  it('accepts http(s) paper urls and rejects other schemes', () => {
    const ok = makeTopic({ papers: [{ title: 'A', url: 'https://example.org/a', year: 2024 }, { title: 'B', arxiv: '2305.13245', year: 2023 }] });
    expect(checkContent({ modules: [makeModule()], topics: [ok], today })).toEqual([]);
    const bad = makeTopic({ papers: [{ title: 'X', url: 'javascript:alert(1)', year: 2024 }] });
    expect(checkContent({ modules: [makeModule()], topics: [bad], today })).toEqual([
      'topic "attention-variants": paper "X" url must start with http:// or https://',
    ]);
  });
});
