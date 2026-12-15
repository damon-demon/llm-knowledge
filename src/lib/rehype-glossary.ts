import type { Element, Root } from 'hast';
import { GLOSSARY } from '../data/glossary';
import { buildIndex, glossaryId, type GlossaryIndex } from './glossary';
import type { GlossaryData } from './types';

/** 这些元素里的文字不标注：链接、按钮、代码、标题、公式等 */
const SKIP_TAGS = new Set(['a', 'button', 'code', 'pre', 'kbd', 'script', 'style', 'svg', 'math', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6']);

/** hast 元素、文本，以及 MDX 的 JSX 元素（mdxJsxFlowElement / mdxJsxTextElement）共用的最小结构 */
interface AnyNode {
  type: string;
  value?: string;
  tagName?: string;
  /** MDX JSX 元素的标签名在 name 上 */
  name?: string;
  properties?: Record<string, unknown>;
  children?: AnyNode[];
}

/** vfile.data 上约定的字段 */
interface GlossaryFileData {
  /** 调用方传入、跨多次渲染共享的"已标注"集合；没有则每个文件单独计算 */
  glossarySeen?: Set<string>;
  astro?: { frontmatter?: Record<string, unknown> };
}

/** 包住缩写的按钮：点一下打开同 id 的弹出框；anchor-name 让弹出框能定位到它旁边 */
export function glossaryButton(term: string): Element {
  const id = glossaryId(term);
  return {
    type: 'element',
    tagName: 'button',
    properties: { type: 'button', className: ['gl'], popoverTarget: id, dataTerm: term, style: `anchor-name: --${id}` },
    children: [{ type: 'text', value: term }],
  };
}

function skipped(node: AnyNode): boolean {
  const tag = node.tagName ?? node.name;
  if (tag && SKIP_TAGS.has(tag)) return true;
  const cls = node.properties?.className;
  return Array.isArray(cls) && cls.some((c) => String(c).startsWith('katex'));
}

/** 把一段文字里还没标注过的词条包成按钮；没有可标注的词时返回 null */
function splitText(value: string, pattern: RegExp, seen: Set<string>): AnyNode[] | null {
  const out: AnyNode[] = [];
  let last = 0;
  for (const m of value.matchAll(pattern)) {
    const term = m[0];
    if (seen.has(term)) continue;
    seen.add(term);
    if (m.index > last) out.push({ type: 'text', value: value.slice(last, m.index) });
    out.push(glossaryButton(term) as AnyNode);
    last = m.index + term.length;
  }
  if (out.length === 0) return null;
  if (last < value.length) out.push({ type: 'text', value: value.slice(last) });
  return out;
}

function walk(node: AnyNode, pattern: RegExp, seen: Set<string>): void {
  const children = node.children;
  if (!children) return;
  for (let i = 0; i < children.length; i++) {
    const child = children[i];
    if (child.type === 'text') {
      const parts = splitText(child.value ?? '', pattern, seen);
      if (parts) {
        children.splice(i, 1, ...parts);
        i += parts.length - 1;
      }
    } else if (child.type === 'element' || child.type === 'mdxJsxFlowElement' || child.type === 'mdxJsxTextElement') {
      if (!skipped(child)) walk(child, pattern, seen);
    }
  }
}

/**
 * 把每个缩写表词条在"本页"第一次出现的地方包成 <button class="gl">。
 * 本次新标注的词按顺序写进 Astro 的 frontmatter.glossaryMarked，页面通过 render(entry).remarkPluginFrontmatter 读取。
 */
export function rehypeGlossary(options: { glossary?: GlossaryData } = {}) {
  const index = buildIndex(options.glossary ?? GLOSSARY);
  return (tree: Root, file: { data: unknown }) => {
    const data = file.data as GlossaryFileData;
    const seen = data.glossarySeen ?? new Set<string>();
    const before = seen.size;
    if (index.pattern) walk(tree as unknown as AnyNode, index.pattern, seen);
    // Set 按插入顺序迭代，新标注的词都在末尾
    const marked = [...seen].slice(before);
    if (data.astro?.frontmatter) data.astro.frontmatter.glossaryMarked = marked;
  };
}
