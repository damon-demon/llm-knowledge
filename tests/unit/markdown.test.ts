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
  it('keeps math', async () => {
    expect(await renderInline('降为 $1/H$')).toContain('class="katex"');
  });
});
