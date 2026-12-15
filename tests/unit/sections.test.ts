import { describe, expect, it } from 'vitest';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkRehype from 'remark-rehype';
import rehypeStringify from 'rehype-stringify';
import { formatLabel, INTERVIEW, sectionLabel } from '../../src/lib/sections';
import { rehypeSectionLabels } from '../../src/lib/rehype-section-labels';

describe('sectionLabel', () => {
  it('maps standard body section titles to numbered labels', () => {
    expect(sectionLabel('直觉')).toBe('01 // intuition');
    expect(sectionLabel(' 手撕 ')).toBe('04 // implementation');
  });
  it('returns null for non-standard titles', () => {
    expect(sectionLabel('补充说明')).toBeNull();
  });
  it('formats fixed sections', () => {
    expect(formatLabel(INTERVIEW)).toBe('05 // interview');
  });
});

describe('rehypeSectionLabels', () => {
  async function run(md: string): Promise<string> {
    const file = await unified().use(remarkParse).use(remarkRehype).use(rehypeSectionLabels).use(rehypeStringify).process(md);
    return String(file);
  }
  it('adds data-label to standard h2 headings only', async () => {
    const html = await run('## 直觉\n\n文字\n\n## 其他\n\n### 推导');
    expect(html).toContain('<h2 data-label="01 // intuition" data-n="01" data-key="intuition">直觉</h2>');
    expect(html).toContain('<h2>其他</h2>');
    expect(html).toContain('<h3>推导</h3>');
  });
});
