/**
 * tool-use-rl 页 Compare 面板的数据：Search-R1、ReTool、ZeroSearch 各一条示意的 rollout。
 * 每段文本要么是策略写的，要么是工具返回的。分词规则和 solutions/rl-gym/tool_use_rl.py 的 tokenize 一样：
 * 一个尖括号标签算 1 个 token，连续的英文字母、数字或下划线算 1 个，其余每个非空白字符算 1 个。
 * 策略写的 token 进 loss（掩码 1），工具返回的 token 掩掉（掩码 0）。
 * 奖励照各自论文的规则算：Search-R1 是精确匹配，ReTool 答对 +1、答错 −1，ZeroSearch 是 F1。
 */

export const TR_KINDS = ['search', 'retool', 'zero'] as const;
export type TrKind = (typeof TR_KINDS)[number];

export type TrWho = 'policy' | 'tool';

export interface TrSeg {
  who: TrWho;
  text: string;
}

export interface TrRollout {
  question: string;
  gold: string;
  /** 写工具返回那几段的是谁 */
  tool: string;
  segs: TrSeg[];
}

export const TR_ROLLOUTS: Record<TrKind, TrRollout> = {
  search: {
    question: '《呐喊》的作者生于哪一年？',
    gold: '1881',
    tool: '检索器',
    segs: [
      { who: 'policy', text: '<think>先查作者</think><search>呐喊 作者</search>' },
      { who: 'tool', text: '<information>《呐喊》是鲁迅的小说集。</information>' },
      { who: 'policy', text: '<search>鲁迅 出生</search>' },
      { who: 'tool', text: '<information>鲁迅生于 1881 年。</information>' },
      { who: 'policy', text: '<answer>1881</answer>' },
    ],
  },
  retool: {
    question: '1 到 100 里能被 3 或 5 整除的数有几个？',
    gold: '47',
    tool: '解释器',
    segs: [
      { who: 'policy', text: '<think>写代码数一下</think><code>print(len([n for n in range(1, 101) if n % 3 == 0 or n % 5 == 0]))</code>' },
      { who: 'tool', text: '<interpreter>47</interpreter>' },
      { who: 'policy', text: '<think>33 + 20 − 6 = 47，对得上</think>\\boxed{47}' },
    ],
  },
  zero: {
    question: '《呐喊》的作者生于哪一年？',
    gold: '1881',
    tool: '模拟器',
    segs: [
      { who: 'policy', text: '<search>呐喊 作者</search>' },
      { who: 'tool', text: '<information>《呐喊》是一部小说集。</information>' },
      { who: 'policy', text: '<search>呐喊 作者 出生</search>' },
      { who: 'tool', text: '<information>《呐喊》的作者鲁迅生于 1881 年。</information>' },
      { who: 'policy', text: '<answer>1881 年</answer>' },
    ],
  },
};

const TOKEN = /<[^<>]+>|[A-Za-z0-9_]+|\S/gu;

/** 一个标签算 1 个 token，连续的英文字母、数字或下划线算 1 个，其余每个非空白字符算 1 个 */
export function trTokens(text: string): string[] {
  return text.match(TOKEN) ?? [];
}

/** 整条 rollout 的 loss mask：策略写的 token 是 1，工具返回的是 0 */
export function trMask(segs: TrSeg[]): number[] {
  return segs.flatMap((s) => trTokens(s.text).map(() => (s.who === 'policy' ? 1 : 0)));
}

export function trCounts(kind: TrKind): { policy: number; tool: number } {
  const mask = trMask(TR_ROLLOUTS[kind].segs);
  const policy = mask.filter((m) => m === 1).length;
  return { policy, tool: mask.length - policy };
}

/** 段里有没有工具调用（搜索或代码） */
export function trIsCall(seg: TrSeg): boolean {
  return seg.who === 'policy' && /<(search|code)>/.test(seg.text);
}

const PUNCT = /[!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~]/g;

/** 精确匹配之前的规范化：小写，去掉英文标点和冠词 a、an、the，空白合成一个空格 */
export function trNormalize(s: string): string {
  return s
    .toLowerCase()
    .replace(PUNCT, '')
    .replace(/\b(a|an|the)\b/g, ' ')
    .split(/\s+/)
    .filter((w) => w.length > 0)
    .join(' ');
}

export function trEm(pred: string, gold: string): number {
  return trNormalize(pred) === trNormalize(gold) ? 1 : 0;
}

/** 规范化以后按空格切词的 F1 */
export function trF1(pred: string, gold: string): number {
  const p = trNormalize(pred).split(' ').filter((w) => w.length > 0);
  const g = trNormalize(gold).split(' ').filter((w) => w.length > 0);
  const left = new Map<string, number>();
  for (const w of g) left.set(w, (left.get(w) ?? 0) + 1);
  let common = 0;
  for (const w of p) {
    const c = left.get(w) ?? 0;
    if (c > 0) {
      common += 1;
      left.set(w, c - 1);
    }
  }
  if (common === 0) return 0;
  const precision = common / p.length;
  const recall = common / g.length;
  return (2 * precision * recall) / (precision + recall);
}

/** 最后一段里的答案：<answer> 里的，或者 \boxed{} 里的 */
export function trAnswer(kind: TrKind): string {
  const last = TR_ROLLOUTS[kind].segs.at(-1)?.text ?? '';
  const m = /<answer>([^<>]*)<\/answer>/.exec(last) ?? /\\boxed\{([^{}]*)\}/.exec(last);
  if (!m) throw new Error(`trAnswer: no answer in the last segment of ${kind}`);
  return m[1];
}

export interface TrReward {
  value: number;
  /** 读数里的说明 */
  text: string;
}

export const trFmt = (x: number) => String(Number(x.toFixed(3)));

export function trReward(kind: TrKind): TrReward {
  const { gold } = TR_ROLLOUTS[kind];
  const ans = trAnswer(kind);
  if (kind === 'search') {
    const em = trEm(ans, gold);
    return { value: em, text: `精确匹配：${ans} 和 ${gold}，奖励 ${em}` };
  }
  if (kind === 'retool') {
    const r = trEm(ans, gold) === 1 ? 1 : -1;
    return { value: r, text: `答案 ${ans}，${r === 1 ? '答对' : '答错'}，奖励 ${r === 1 ? '+1' : '−1'}（答错是 −1）` };
  }
  const f1 = trF1(ans, gold);
  return { value: f1, text: `F1：「${ans}」对「${gold}」，奖励 ${trFmt(f1)}（精确匹配给 ${trEm(ans, gold)}）` };
}
