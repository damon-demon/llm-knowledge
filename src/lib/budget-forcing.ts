/**
 * thinking-budget「图示」：s1（2501.19393）的 budget forcing，在一个按脚本出 token 的玩具模型上走一遍。
 * 玩具模型：第一次想写 8 个 token 就结束思考；每被追加一次「Wait」，就再想 3 个、2 个 token（之后都是 2 个）。
 * 三种情况：不加预算；上限 5（到上限就接上 </think> 和「Final Answer:」）；下限 13（想结束时屏蔽 </think>，接上「Wait」）。
 * 和 solutions/reasoning/thinking_budget.py 的 budget_forcing 是同一个循环，测试锁定的数字相同。示意：长度是假设的。
 */

export const END = '</think>';
export const WAIT = 'Wait';
export const ANSWER_PREFIX = 'Final Answer:';
export const THINK = 't';

/** 玩具模型：第 k 次（从 0 起）开始想时要想几个 token 才结束 */
export const SEGMENTS = [8, 3, 2] as const;
export const CAP = 5;
export const FLOOR = 13;

/** 按脚本出 token：距上一个 Wait（或开头）已经写了 want 个 token 就写 </think>，否则写一个普通 token */
export function scriptedThinker(segments: readonly number[] = SEGMENTS): (thinking: readonly string[]) => string {
  return (thinking) => {
    const waits = thinking.filter((t) => t === WAIT).length;
    const want = segments[Math.min(waits, segments.length - 1)];
    const last = thinking.lastIndexOf(WAIT);
    const since = thinking.length - (last + 1);
    return since >= want ? END : THINK;
  };
}

export interface ForcingResult {
  thinking: string[];
  waits: number;
  /** 思考之后接上的：自然结束是 [</think>]，到上限被截断是 [</think>, Final Answer:] */
  tail: string[];
}

/** budget forcing 的解码循环（和 thinking_budget.py 一样）：maxThink 是上限（null 不设），minThink 是下限 */
export function budgetForcing(next: (thinking: readonly string[]) => string, maxThink: number | null = null, minThink = 0): ForcingResult {
  if (maxThink !== null && minThink > maxThink) throw new Error(`下限 ${minThink} 不能超过上限 ${maxThink}`);
  const thinking: string[] = [];
  let waits = 0;
  while (maxThink === null || thinking.length < maxThink) {
    const tok = next(thinking);
    if (tok === END) {
      if (thinking.length < minThink) {
        thinking.push(WAIT);
        waits += 1;
        continue;
      }
      return { thinking, waits, tail: [END] };
    }
    thinking.push(tok);
  }
  return { thinking, waits, tail: [END, ANSWER_PREFIX] };
}

export type LaneId = 'free' | 'cap' | 'floor';
export interface Lane {
  id: LaneId;
  label: string;
  result: ForcingResult;
}

/** 图里的三条：不加预算、上限 5、下限 13 */
export function lanes(): Lane[] {
  const t = scriptedThinker();
  return [
    { id: 'free', label: '不加预算', result: budgetForcing(t) },
    { id: 'cap', label: `上限 ${CAP}`, result: budgetForcing(t, CAP) },
    { id: 'floor', label: `下限 ${FLOOR}`, result: budgetForcing(t, null, FLOOR) },
  ];
}

/** 每一步画到哪里：第几条画了多少个 token（含结尾），以及读数出不出来 */
export const BUDGET_STEP_COUNT = 5;
export function visibleTokens(step: number, lane: number): number {
  const all = lanes()[lane];
  const n = all.result.thinking.length + all.result.tail.length;
  if (lane === 0) return n;
  if (lane === 1) return step >= 1 ? n : 0;
  if (step < 2) return 0;
  if (step === 2) return all.result.thinking.indexOf(WAIT) + 1;
  return n;
}
export const showReadout = (step: number): boolean => step === BUDGET_STEP_COUNT - 1;

/** 几何（SVG 坐标）：每条一行，左边是名字，右边一格一个 token；Wait、</think>、Final Answer: 的格子更宽 */
export const BF = {
  W: 360,
  LABEL_W: 50,
  TOP: 16,
  LANE_GAP: 34,
  CELL_H: 14,
  GAP: 2,
} as const;
export const CELL_W: Record<string, number> = { [THINK]: 14, [WAIT]: 26, [END]: 38, [ANSWER_PREFIX]: 68 };
export const BF_H = BF.TOP + 3 * BF.LANE_GAP - 6;
export const laneY = (lane: number): number => BF.TOP + lane * BF.LANE_GAP;

/** 一条里每个 token 的左边 x 和宽度 */
export function tokenBoxes(tokens: readonly string[]): { x: number; w: number }[] {
  let x = BF.LABEL_W;
  return tokens.map((t) => {
    const w = CELL_W[t];
    const box = { x, w };
    x += w + BF.GAP;
    return box;
  });
}
