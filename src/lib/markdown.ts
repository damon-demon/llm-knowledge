import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkMath from 'remark-math';
import remarkRehype from 'remark-rehype';
import rehypeKatex from 'rehype-katex';
import rehypeStringify from 'rehype-stringify';
import { rehypeCode } from './rehype-code';
import { rehypeGlossary } from './rehype-glossary';

const base = () => unified().use(remarkParse).use(remarkMath).use(remarkRehype).use(rehypeKatex).use(rehypeCode);
const plain = base().use(rehypeStringify);
const marking = base().use(rehypeGlossary).use(rehypeStringify);

export interface RenderOptions {
  /** 传入时标注缩写：只标 seen 里还没有的词的第一次出现，并把它们加进 seen */
  glossarySeen?: Set<string>;
}

/** 头部字段（keyPoints、问答）里的 Markdown → HTML。内容由我们自己撰写，不处理用户输入。 */
export async function renderMarkdown(md: string, opts: RenderOptions = {}): Promise<string> {
  const file = opts.glossarySeen
    ? await marking.process({ value: md, data: { glossarySeen: opts.glossarySeen } })
    : await plain.process(md);
  return String(file).trim();
}

/** 单段文字的行内渲染：去掉外层 <p>。 */
export async function renderInline(md: string, opts: RenderOptions = {}): Promise<string> {
  const html = await renderMarkdown(md, opts);
  const m = /^<p>([\s\S]*)<\/p>$/.exec(html);
  // 只有一个段落时才去掉 <p>；多段落原样返回，避免留下不配对的 </p><p>
  return m && !/<\/?p[\s>]/.test(m[1]) ? m[1] : html;
}
