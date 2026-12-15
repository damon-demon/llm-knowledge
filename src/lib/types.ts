export const QUESTION_TYPES = ['概念', '对比', '计算', '开放', '手撕'] as const;
export type QuestionType = (typeof QUESTION_TYPES)[number];

/** 题型 → CSS class 后缀 */
export const TYPE_KEYS: Record<QuestionType, string> = {
  概念: 'concept',
  对比: 'compare',
  计算: 'calc',
  开放: 'open',
  手撕: 'code',
};

export const GROUP_IDS = ['foundations', 'models', 'post-training', 'inference-apps', 'cross-cutting'] as const;
export type GroupId = (typeof GROUP_IDS)[number];

export const GROUPS: ReadonlyArray<{ id: GroupId; name: string }> = [
  { id: 'foundations', name: '基础层' },
  { id: 'models', name: '模型与训练' },
  { id: 'post-training', name: '后训练' },
  { id: 'inference-apps', name: '推理与应用' },
  { id: 'cross-cutting', name: '横向模块' },
];

export const CODING_MODULE = 'coding';

/** 这些名字被固定页面占用，不能用作模块 id 或知识点 id */
export const RESERVED_IDS: readonly string[] = ['quiz', 'search', 'pagefind', '404'];

export interface ModuleData {
  id: string;
  name: string;
  group: GroupId;
  order: number;
  description: string;
  highlights: string[];
}

export interface Stat {
  value: string;
  label: string;
}

export interface Paper {
  title: string;
  arxiv?: string;
  url?: string;
  year: number;
}

export interface QuestionData {
  id: string;
  type: QuestionType;
  q: string;
  a: string;
}

export interface TopicData {
  id: string;
  folder: string;
  title: string;
  module: string;
  order: number;
  summary: string;
  keyPoints: string[];
  stats: Stat[];
  questions: QuestionData[];
  related: string[];
  papers: Paper[];
  reviewed: boolean;
  updated: Date;
  /** MDX 正文原文（不含 frontmatter），只用于构建期检查 */
  body: string;
}

/** 缩写表的一条 */
export interface GlossaryEntry {
  /** 原文写法，区分大小写，如 'MHA'、'RoPE'、'BF16' */
  term: string;
  /** 英文全称 */
  full: string;
  /** 中文名 */
  zh: string;
  /** 一句话解释 */
  desc: string;
  /** 详解所在的知识点 id */
  topic?: string;
}

export interface GlossaryData {
  entries: GlossaryEntry[];
  /** 不需要解释的全大写词（单位等）：不检查、不标注 */
  ignore: string[];
}
