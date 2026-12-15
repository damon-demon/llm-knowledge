import { describe, expect, it } from 'vitest';
import { renderInline, renderMarkdown } from '../../src/lib/markdown';

describe('renderMarkdown', () => {
  it('renders inline and display math with KaTeX', async () => {
    const html = await renderMarkdown('设 $x^2$ 为平方。\n\n$$\na + b\n$$');
    expect(html).toContain('class="katex"');
    expect(html).toContain('katex-display');
  });
  it('highlights fenced code blocks with Shiki, like MDX code blocks', async () => {
    const html = await renderMarkdown('```python\nprint(1)\n```');
    expect(html.startsWith('<pre ')).toBe(true);
    expect(html).toContain('class="astro-code shiki shiki-themes github-light github-dark"');
    expect(html).toContain('--shiki-dark-bg:');
    expect(html).toContain('data-language="python"');
    expect(html).toMatch(/<span style="color:#[0-9A-F]{6};--shiki-dark:#[0-9A-F]{6}">print<\/span>/i);
    expect(html).not.toContain('language-python');
  });
  it('matches the language case-insensitively and accepts aliases', async () => {
    const html = await renderMarkdown('```Python\nprint(1)\n```');
    expect(html).toContain('data-language="python"');
    expect(html).toContain('astro-code');
    expect(await renderMarkdown('```py\nprint(1)\n```')).toContain('astro-code');
  });
  it('leaves code blocks without a known language alone', async () => {
    expect(await renderMarkdown('```\nplain\n```')).toBe('<pre><code>plain\n</code></pre>');
    expect(await renderMarkdown('```nope\nx\n```')).toBe('<pre><code class="language-nope">x\n</code></pre>');
  });
  it('does not mark glossary terms inside highlighted code', async () => {
    const html = await renderMarkdown('GQA\n\n```python\nGQA = 1\n```', { glossarySeen: new Set() });
    expect(html.match(/class="gl"/g)).toHaveLength(1);
  });
  it('renders lists and bold text', async () => {
    const html = await renderMarkdown('- **a**\n- b');
    expect(html).toContain('<li><strong>a</strong></li>');
  });
});

describe('renderInline', () => {
  it('drops the wrapping paragraph', async () => {
    expect(await renderInline('**a** b')).toBe('<strong>a</strong> b');
  });
  it('keeps multi-paragraph input as balanced paragraphs', async () => {
    expect(await renderInline('a\n\nb')).toBe('<p>a</p>\n<p>b</p>');
  });
  it('keeps math', async () => {
    expect(await renderInline('降为 $1/H$')).toContain('class="katex"');
  });
});

describe('glossary marking', () => {
  it('marks first occurrences and records them in the shared seen set', async () => {
    const seen = new Set<string>();
    const first = await renderMarkdown('GQA 与 MHA，GQA', { glossarySeen: seen });
    expect(first.match(/class="gl"/g)).toHaveLength(2);
    expect(first).toContain('data-term="GQA"');
    expect(first).toContain('data-term="MHA"');
    const second = await renderMarkdown('GQA 再次出现', { glossarySeen: seen });
    expect(second).not.toContain('class="gl"');
    expect([...seen]).toEqual(['GQA', 'MHA']);
  });
  it('does not mark anything without options', async () => {
    expect(await renderMarkdown('GQA')).toBe('<p>GQA</p>');
  });
  it('renderInline passes the seen set through and still drops the paragraph', async () => {
    const html = await renderInline('BF16 显存', { glossarySeen: new Set() });
    expect(html.startsWith('<button')).toBe(true);
    expect(html).toContain('data-term="BF16"');
  });
});
