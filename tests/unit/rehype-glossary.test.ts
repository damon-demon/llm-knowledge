import { describe, expect, it } from 'vitest';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkMath from 'remark-math';
import remarkRehype from 'remark-rehype';
import rehypeKatex from 'rehype-katex';
import rehypeStringify from 'rehype-stringify';
import { rehypeGlossary } from '../../src/lib/rehype-glossary';
import type { GlossaryData } from '../../src/lib/types';

const glossary: GlossaryData = {
  entries: [
    { term: 'GQA', full: 'Grouped-Query Attention', zh: '分组查询注意力', desc: 'd' },
    { term: 'KV', full: 'Key / Value', zh: '键 / 值', desc: 'd' },
  ],
  ignore: [],
};

async function run(md: string, data: Record<string, unknown> = {}) {
  const file = await unified()
    .use(remarkParse)
    .use(remarkMath)
    .use(remarkRehype)
    .use(rehypeKatex)
    .use(rehypeGlossary, { glossary })
    .use(rehypeStringify)
    .process({ value: md, data });
  return { html: String(file), data: file.data as Record<string, any> };
}

const marks = (html: string) => [...html.matchAll(/data-term="([^"]+)"/g)].map((m) => m[1]);
const BTN = (term: string, id: string) =>
  `<button type="button" class="gl" popovertarget="${id}" data-term="${term}" style="anchor-name: --${id}">${term}</button>`;

describe('rehypeGlossary', () => {
  it('wraps only the first occurrence of each term', async () => {
    const { html } = await run('GQA 和 KV，再说 GQA 与 KV');
    expect(html).toBe(`<p>${BTN('GQA', 'gl-gqa')} 和 ${BTN('KV', 'gl-kv')}，再说 GQA 与 KV</p>`);
  });

  it('skips headings, links, code and math, then marks the next plain occurrence', async () => {
    const md = '## GQA 标题\n\n[GQA](https://x.org) 与 `GQA` 与 $\\text{GQA}$\n\n```py\nGQA = 1\n```\n\n正文 GQA';
    const { html } = await run(md);
    expect(marks(html)).toEqual(['GQA']);
    expect(html).toContain(`<p>正文 ${BTN('GQA', 'gl-gqa')}</p>`);
    expect(html).toContain('<h2>GQA 标题</h2>');
  });

  it('leaves text without glossary terms untouched', async () => {
    const { html } = await run('gqa kv GQAs');
    expect(html).toBe('<p>gqa kv GQAs</p>');
  });

  it('shares a seen set across renders', async () => {
    const seen = new Set(['GQA']);
    const { html } = await run('GQA 和 KV', { glossarySeen: seen });
    expect(marks(html)).toEqual(['KV']);
    expect([...seen]).toEqual(['GQA', 'KV']);
  });

  it('writes the newly marked terms into the Astro frontmatter in order', async () => {
    const { data } = await run('KV 与 GQA，GQA', { astro: { frontmatter: {} } });
    expect(data.astro.frontmatter.glossaryMarked).toEqual(['KV', 'GQA']);
  });

  it('reports only terms marked in this render', async () => {
    const { data } = await run('KV 与 GQA', { glossarySeen: new Set(['GQA']), astro: { frontmatter: {} } });
    expect(data.astro.frontmatter.glossaryMarked).toEqual(['KV']);
  });
});
