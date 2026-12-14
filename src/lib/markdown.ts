import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkMath from 'remark-math';
import remarkRehype from 'remark-rehype';
import rehypeKatex from 'rehype-katex';
import rehypeStringify from 'rehype-stringify';

const processor = unified().use(remarkParse).use(remarkMath).use(remarkRehype).use(rehypeKatex).use(rehypeStringify);

/** 头部字段（keyPoints、问答）里的 Markdown → HTML。内容由我们自己撰写，不处理用户输入。 */
export async function renderMarkdown(md: string): Promise<string> {
  return String(await processor.process(md)).trim();
}

/** 单段文字的行内渲染：去掉外层 <p>。 */
export async function renderInline(md: string): Promise<string> {
  const html = await renderMarkdown(md);
  const m = /^<p>([\s\S]*)<\/p>$/.exec(html);
  return m ? m[1] : html;
}
