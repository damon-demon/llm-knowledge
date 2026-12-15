import type { GlossaryData, GlossaryEntry } from './types';

/** 至少 2 个大写字母、只由大写字母和数字组成、前后不紧挨字母数字的词，如 GQA、KV、BF16 */
const ABBR = /(?<![A-Za-z0-9])[A-Z][A-Z0-9]*[A-Z][A-Z0-9]*(?![A-Za-z0-9])/g;

export function findAbbreviations(text: string): string[] {
  return [...text.matchAll(ABBR)].map((m) => m[0]);
}

/**
 * 只保留 Markdown / MDX 里的正文文字：去掉代码块、行内代码、数学公式、HTML / MDX 注释、
 * 链接地址、import / export 行和 JSX / HTML 标签（标签之间的文字保留）。
 */
export function proseOf(md: string): string {
  return md
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/~~~[\s\S]*?~~~/g, ' ')
    .replace(/`[^`\n]*`/g, ' ')
    .replace(/\$\$[\s\S]*?\$\$/g, ' ')
    .replace(/\$[^$\n]*\$/g, ' ')
    .replace(/<!--[\s\S]*?-->/g, ' ')
    .replace(/\{\/\*[\s\S]*?\*\/\}/g, ' ')
    .replace(/\]\([^)]*\)/g, '] ')
    .replace(/^(?:import|export)\s.*$/gm, ' ')
    .replace(/<\/?[A-Za-z][^>]*>/g, ' ');
}

export interface GlossaryIndex {
  byTerm: Map<string, GlossaryEntry>;
  /** 匹配任一词条：长词优先、区分大小写、前后不紧挨字母数字；没有词条时为 null */
  pattern: RegExp | null;
  ignore: Set<string>;
}

const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const unique = <T>(xs: T[]): T[] => [...new Set(xs)];

export function buildIndex(data: GlossaryData): GlossaryIndex {
  const byTerm = new Map(data.entries.map((e) => [e.term, e] as const));
  const terms = [...byTerm.keys()].sort((a, b) => b.length - a.length).map(escapeRe);
  const pattern = terms.length > 0 ? new RegExp(`(?<![A-Za-z0-9])(?:${terms.join('|')})(?![A-Za-z0-9])`, 'g') : null;
  return { byTerm, pattern, ignore: new Set(data.ignore) };
}

/** 文本里出现的缩写表词条：按第一次出现的顺序、去重 */
export function findTerms(text: string, index: GlossaryIndex): string[] {
  if (!index.pattern) return [];
  return unique([...text.matchAll(index.pattern)].map((m) => m[0]));
}

/** 文本里既不在缩写表、也不在忽略表里的全大写缩写：按出现顺序、去重 */
export function unknownAbbreviations(text: string, index: GlossaryIndex): string[] {
  return unique(findAbbreviations(text).filter((a) => !index.byTerm.has(a) && !index.ignore.has(a)));
}

/** 词条对应的弹出框 id；加上 `--` 前缀就是 CSS anchor 名 */
export function glossaryId(term: string): string {
  return `gl-${term.toLowerCase().replace(/[^a-z0-9]+/g, '-')}`;
}

/** 详解页上展示的一条缩写 */
export interface PageAbbr extends GlossaryEntry {
  /** 弹出框 id，等于 glossaryId(term) */
  id: string;
  /** 详解链接：词条有 topic 且不是当前页时才有 */
  href?: string;
  topicTitle?: string;
}

/**
 * 本页缩写，按第一次出现的顺序。
 * texts：页面上的 Markdown 片段，按页面顺序排列。
 * extra：插件标注过、但文字扫描可能漏掉的词（例如只出现在 JSX 子元素里），补在最后。
 */
export function pageTerms(texts: string[], extra: Iterable<string>, index: GlossaryIndex): string[] {
  const found = texts.flatMap((s) => findTerms(proseOf(s), index));
  return unique([...found, ...[...extra].filter((t) => index.byTerm.has(t))]);
}

export function pageAbbrs(
  terms: string[],
  index: GlossaryIndex,
  currentTopic: string,
  link: (topicId: string) => { title: string; href: string },
): PageAbbr[] {
  return terms.map((term) => {
    const e = index.byTerm.get(term)!;
    const target = e.topic && e.topic !== currentTopic ? link(e.topic) : undefined;
    return { ...e, id: glossaryId(term), href: target?.href, topicTitle: target?.title };
  });
}
