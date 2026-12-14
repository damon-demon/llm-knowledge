import { QUESTION_TYPES, type QuestionData, type QuestionType, type TopicData } from './types';

export interface QuizQuestion extends QuestionData {
  topicId: string;
  topicTitle: string;
  moduleId: string;
}

export function flattenQuestions(topics: TopicData[]): QuizQuestion[] {
  return topics.flatMap((t) => t.questions.map((q) => ({ ...q, topicId: t.id, topicTitle: t.title, moduleId: t.module })));
}

/** 空数组或空字符串表示"不限" */
export interface QuizFilter {
  modules?: readonly string[];
  types?: readonly string[];
  query?: string;
}

export interface Filterable {
  moduleId: string;
  type: string;
  text: string;
}

export function matchesFilter(item: Filterable, f: QuizFilter): boolean {
  if (f.modules && f.modules.length > 0 && !f.modules.includes(item.moduleId)) return false;
  if (f.types && f.types.length > 0 && !f.types.includes(item.type)) return false;
  const q = (f.query ?? '').trim().toLowerCase();
  return q === '' || item.text.toLowerCase().includes(q);
}

export function groupByType<T extends { type: QuestionType }>(qs: T[]): { type: QuestionType; questions: T[] }[] {
  return QUESTION_TYPES.map((type) => ({ type, questions: qs.filter((q) => q.type === type) })).filter(
    (g) => g.questions.length > 0,
  );
}

export type Rng = () => number;

/** Fisher–Yates，返回新数组 */
export function shuffle<T>(items: readonly T[], rng: Rng = Math.random): T[] {
  const a = [...items];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

export interface Deck<T> {
  next(): T | null;
  readonly total: number;
  /** 已经发出的张数（= 当前题的序号，从 1 开始计） */
  readonly position: number;
}

/** 一轮之内不重复：开始时洗一次牌，按顺序发完为止。 */
export function createDeck<T>(items: readonly T[], rng: Rng = Math.random): Deck<T> {
  const order = shuffle(items, rng);
  let pos = 0;
  return {
    next: () => (pos < order.length ? order[pos++] : null),
    get total() {
      return order.length;
    },
    get position() {
      return pos;
    },
  };
}
