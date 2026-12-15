import { describe, expect, it } from 'vitest';
import { renderInline, renderMarkdown } from '../../src/lib/markdown';

describe('renderMarkdown', () => {
  it('renders inline and display math with KaTeX', async () => {
    const html = await renderMarkdown('设 $x^2$ 为平方。\n\n$$\na + b\n$$');
    expect(html).toContain('class="katex"');
    expect(html).toContain('katex-display');
  });
  it('renders fenced code blocks with a language class', async () => {
    const html = await renderMarkdown('```python\nprint(1)\n```');
    expect(html).toContain('<pre><code class="language-python">');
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
