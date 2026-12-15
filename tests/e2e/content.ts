import { readdirSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { parse } from 'yaml';
import { CODING_MODULE, QUESTION_TYPES, type QuestionType } from '../../src/lib/types';

/**
 * E2E 用的「内容真值」：测试时直接读 src/content 里的文件，算出页面上应该出现的数字。
 * 增删知识点、题目、论文或改 reviewed 时，这里自动跟上，不用改任何写死的总数。
 * 计数规则照抄 src/lib/site-model.ts（moduleStats、hasCoding），但不 import 它：这样页面算错了，测试才发现得了。
 */

export interface TopicInfo {
  id: string;
  module: string;
  title: string;
  questions: { id: string; type: QuestionType }[];
  /** 论文总数（大于 0 时页面上有「论文」一节） */
  papers: number;
  /** 有 arXiv 编号的论文数（页面上渲染成 https://arxiv.org/abs/… 链接） */
  arxivPapers: number;
  related: string[];
  reviewed: boolean;
  /** 含手撕：有「手撕」题，或正文里有 `## 手撕` 一节 */
  coding: boolean;
  /** 正文里的二级标题，按出现顺序，例如 ['直觉', '图示', '推导', '手撕'] */
  sections: string[];
}

const CONTENT = fileURLToPath(new URL('../../src/content/', import.meta.url));

function readTopic(rel: string): TopicInfo {
  const src = readFileSync(`${CONTENT}topics/${rel}`, 'utf8');
  const m = /^---\r?\n([\s\S]*?)\r?\n---\r?\n([\s\S]*)$/.exec(src);
  if (!m) throw new Error(`${rel}: no frontmatter`);
  const fm = parse(m[1]) as {
    title: string;
    module: string;
    questions: { id: string; type: QuestionType }[];
    papers?: { arxiv?: string }[];
    related?: string[];
    reviewed: boolean;
  };
  const questions = fm.questions.map((q) => ({ id: q.id, type: q.type }));
  return {
    id: rel.split('/').pop()!.replace(/\.mdx$/, ''),
    module: fm.module,
    title: fm.title,
    questions,
    papers: (fm.papers ?? []).length,
    arxivPapers: (fm.papers ?? []).filter((p) => p.arxiv).length,
    related: fm.related ?? [],
    reviewed: fm.reviewed,
    coding: questions.some((q) => q.type === '手撕') || /^##[ \t]+手撕[ \t]*$/m.test(m[2]),
    sections: [...m[2].matchAll(/^##[ \t]+(.+?)[ \t]*$/gm)].map((h) => h[1]),
  };
}

export const TOPICS: TopicInfo[] = readdirSync(`${CONTENT}topics`, { recursive: true, encoding: 'utf8' })
  .filter((f) => f.endsWith('.mdx'))
  .map((f) => readTopic(f.split('\\').join('/')))
  .sort((a, b) => a.id.localeCompare(b.id));

export const MODULE_IDS: string[] = (parse(readFileSync(`${CONTENT}modules.yaml`, 'utf8')) as { id: string }[]).map((m) => m.id);

export function topic(id: string): TopicInfo {
  const t = TOPICS.find((x) => x.id === id);
  if (!t) throw new Error(`unknown topic "${id}"`);
  return t;
}

/** 首页卡片和模块页用的统计；coding 模块另外汇总其他模块里含手撕的知识点和手撕题 */
export function moduleStats(id: string): { topics: number; questions: number } {
  const own = TOPICS.filter((t) => t.module === id);
  let topics = own.length;
  let questions = own.reduce((n, t) => n + t.questions.length, 0);
  if (id === CODING_MODULE) {
    const others = TOPICS.filter((t) => t.module !== CODING_MODULE && t.coding);
    topics += others.length;
    questions += others.reduce((n, t) => n + t.questions.filter((q) => q.type === '手撕').length, 0);
  }
  return { topics, questions };
}

/** 首页卡片上的文字，例如「1 个知识点 · 5 题」 */
export const tileText = (id: string): string => {
  const s = moduleStats(id);
  return `${s.topics} 个知识点 · ${s.questions} 题`;
};

/** 有内容、首页上可以点开的模块，按 modules.yaml 的顺序 */
export const CLICKABLE_MODULES: string[] = MODULE_IDS.filter((id) => moduleStats(id).topics > 0);

/** 题库：全部题目数，以及每种题型的题数（只列出现过的题型，顺序同 QUESTION_TYPES） */
export const ALL_QUESTIONS = TOPICS.flatMap((t) => t.questions);
export const TYPE_COUNTS: [QuestionType, number][] = QUESTION_TYPES.map(
  (type) => [type, ALL_QUESTIONS.filter((q) => q.type === type).length] as [QuestionType, number],
).filter(([, n]) => n > 0);

/** 题库按模块筛选时的题数：只算这个模块自己的知识点（不含 coding 的汇总） */
export const moduleQuestionCount = (id: string): number =>
  TOPICS.filter((t) => t.module === id).reduce((n, t) => n + t.questions.length, 0);
