/**
 * rl-env-interface 的图：一个只会加法和乘法的玩具工具环境（CalcEnv）和一条 3 轮的 rollout（示意）。
 * 和 solutions/rl-gym/rl_env_interface.py 一一对应：同一个词表、同一个最长匹配的分词、同一张 log π 的表、同样的 reset / step 和 rollout。
 */

/** 玩具词表：标签、几个数和运算符。编码按最长匹配（分词器的切法），解码直接拼接 */
export const RE_VOCAB = ['<calc>', '</calc>', '<result>', '</result>', '<answer>', '</answer>', '(', ')', '+', '×', '=?', '3', '6', '12', '17', '25', '42', '126'] as const;

/** 假策略给每个 token 的 log π（和上下文无关，数是编的） */
export const RE_LOGP: Record<string, number> = {
  '<calc>': -0.2,
  '</calc>': -0.1,
  '<result>': -6.5,
  '</result>': -5.2,
  '<answer>': -0.3,
  '</answer>': -0.1,
  '(': -3.1,
  ')': -2.8,
  '+': -0.2,
  '×': -0.3,
  '=?': -4.0,
  '3': -0.2,
  '6': -0.4,
  '12': -0.9,
  '17': -0.4,
  '25': -0.3,
  '42': -0.2,
  '126': -2.6,
};

export const RE_QUESTION = '(17+25)×3=?';
export const RE_ANSWER = '126';

/** 三轮的脚本：两次调计算器，最后提交答案；第 3 轮把 126 写成 12 和 6 两个 token（采样不保证和分词器的切法一样） */
export const RE_TURNS: string[][] = [
  ['<calc>', '17', '+', '25', '</calc>'],
  ['<calc>', '42', '×', '3', '</calc>'],
  ['<answer>', '12', '6', '</answer>'],
];
/** 单轮 RLVR：第一轮就直接写答案 */
export const RE_ONE_TURN: string[][] = [['<answer>', '126', '</answer>']];

/** 最长匹配：每个位置取词表里能匹配上的最长 token；匹配不上就报错 */
export function reEncode(text: string): string[] {
  const vocab = [...RE_VOCAB].sort((x, y) => y.length - x.length);
  const out: string[] = [];
  let i = 0;
  while (i < text.length) {
    const t = vocab.find((v) => text.startsWith(v, i));
    if (!t) throw new Error(`reEncode: no token at ${i} in ${JSON.stringify(text)}`);
    out.push(t);
    i += t.length;
  }
  return out;
}

export const reDecode = (toks: string[]): string => toks.join('');

/** 计算器：只认整数、+、× 和括号（递归下降）；写错了返回 null */
export function reEval(expr: string): number | null {
  let i = 0;
  const num = (): number | null => {
    if (expr[i] === '(') {
      i++;
      const v = sum();
      if (v === null || expr[i] !== ')') return null;
      i++;
      return v;
    }
    const m = /^\d+/.exec(expr.slice(i));
    if (!m) return null;
    i += m[0].length;
    return Number(m[0]);
  };
  const prod = (): number | null => {
    let v = num();
    while (v !== null && expr[i] === '×') {
      i++;
      const w = num();
      v = w === null ? null : v * w;
    }
    return v;
  };
  const sum = (): number | null => {
    let v = prod();
    while (v !== null && expr[i] === '+') {
      i++;
      const w = prod();
      v = w === null ? null : v + w;
    }
    return v;
  };
  const v = sum();
  return v !== null && i === expr.length ? v : null;
}

export interface ReStep {
  obs: string;
  reward: number;
  terminated: boolean;
  truncated: boolean;
}

/** step：提交答案就终止（对了 1 分）；调计算器返回结果；写得不对就终止、0 分。没终止、轮数到了上限就截断 */
export function reStep(action: string, turn: number, maxTurns: number): ReStep {
  const ans = /^<answer>(.*)<\/answer>$/.exec(action);
  const calc = /^<calc>(.*)<\/calc>$/.exec(action);
  const v = calc ? reEval(calc[1]) : null;
  let obs = '';
  let reward = 0;
  let terminated = true;
  if (ans) reward = ans[1] === RE_ANSWER ? 1 : 0;
  else if (v !== null) {
    obs = `<result>${v}</result>`;
    terminated = false;
  }
  const truncated = !terminated && turn >= maxTurns;
  return { obs, reward, terminated, truncated };
}

export type ReRole = 'obs' | 'act';
export interface ReSeg {
  /** o0、a0、o1…… */
  key: string;
  role: ReRole;
  toks: string[];
  /** 每个 token 的 loss mask：策略写的是 1，题目和观测是 0 */
  mask: number[];
  /** 采样时记下的 log π；观测的 token 记 0 */
  lp: number[];
}
export interface ReRollout {
  segs: ReSeg[];
  rewards: number[];
  terminated: boolean;
  truncated: boolean;
}

/** 多轮 rollout：reset 的观测 → 每轮策略写一整轮、环境回一个观测；终止或截断就停。截断时最后的观测也留着（价值目标要用 s_T） */
export function reRollout(turns: string[][], maxTurns: number): ReRollout {
  const o0 = reEncode(RE_QUESTION);
  const segs: ReSeg[] = [{ key: 'o0', role: 'obs', toks: o0, mask: o0.map(() => 0), lp: o0.map(() => 0) }];
  const rewards: number[] = [];
  for (let t = 0; t < turns.length; t++) {
    const toks = turns[t];
    segs.push({ key: `a${t}`, role: 'act', toks, mask: toks.map(() => 1), lp: toks.map((x) => RE_LOGP[x]) });
    const r = reStep(reDecode(toks), t + 1, maxTurns);
    rewards.push(r.reward);
    if (r.obs) {
      const ob = reEncode(r.obs);
      segs.push({ key: `o${t + 1}`, role: 'obs', toks: ob, mask: ob.map(() => 0), lp: ob.map(() => 0) });
    }
    if (r.terminated || r.truncated) return { segs, rewards, terminated: r.terminated, truncated: r.truncated };
  }
  return { segs, rewards, terminated: false, truncated: false };
}

/** 训练端按记下的 token 重算的 log π（mask 0 的位置记 0） */
export const reReplay = (toks: string[], mask: number[]): number[] => toks.map((t, j) => (mask[j] ? RE_LOGP[t] : 0));

export const reSum = (xs: number[]): number => xs.reduce((s, x) => s + x, 0);

/** 三条 rollout：3 轮终止、上限 2 轮截断、单轮 */
export const RE_FULL = reRollout(RE_TURNS, 3);
export const RE_TRUNC = reRollout(RE_TURNS, 2);
export const RE_SINGLE = reRollout(RE_ONE_TURN, 1);

/** 第 step 步画哪些段：①–⑤ 是 3 轮的 rollout 一段一段出来，⑥ 截断，⑦ 单轮；⑧ 是重新分词（单独画） */
export function reSegs(step: number): ReSeg[] {
  const shown = [1, 2, 3, 5, 6];
  if (step <= 4) return RE_FULL.segs.slice(0, shown[step]);
  if (step === 5) return RE_TRUNC.segs;
  if (step === 6) return RE_SINGLE.segs;
  return [];
}

/** 读数：mask 为 1 和 0 的 token 数、mask 为 1 的 log π 之和 */
export function reCounts(segs: ReSeg[]): { mask1: number; mask0: number; logp: number } {
  const mask = segs.flatMap((s) => s.mask);
  const lp = segs.flatMap((s) => s.lp.filter((_, j) => s.mask[j]));
  return { mask1: mask.filter((m) => m === 1).length, mask0: mask.filter((m) => m === 0).length, logp: reSum(lp) };
}

/** 第 ⑧ 步：采样时的切法和解码后重新分词的切法 */
export const RE_SAMPLED = RE_TURNS[2];
export const RE_RETOK = reEncode(reDecode(RE_SAMPLED));

/** 几何（viewBox 320 × 212）：每段一行，块下面是 mask 或 log π */
export const REX = { W: 320, H: 212, LX: 4, X0: 26, X0_TRAP: 50, TRAP_MIN: 20, Y0: 6, RP: 30, TH: 14, GAP: 3, CW: 5, PAD: 6, END_DY: 12 } as const;

/** token 块的宽度：每个字符 5 个单位，加 6 个单位的边，不小于 min（第 ⑧ 步块下面是 log π，要放得下「−0.9」） */
export const reTokW = (tok: string, min = 0): number => Math.max([...tok].length * REX.CW + REX.PAD, min);

/** 一行里每个块的左边 x */
export function reTokX(toks: string[], x0: number = REX.X0, min = 0): number[] {
  const xs: number[] = [];
  let x = x0;
  for (const t of toks) {
    xs.push(x);
    x += reTokW(t, min) + REX.GAP;
  }
  return xs;
}

export const reRowY = (i: number): number => REX.Y0 + i * REX.RP;

const SUB = '₀₁₂₃₄₅₆₇₈₉';
/** o0 → o₀ */
export const reLabel = (key: string): string => key[0] + [...key.slice(1)].map((d) => SUB[Number(d)]).join('');

/** 一位小数、真正的负号 */
export const reFmt = (v: number): string => (Math.abs(v) < 0.05 ? '0' : v.toFixed(1)).replace('-', '−');
