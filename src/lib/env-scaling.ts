/**
 * env-scaling 的图：四类环境来源各一个面板（示意）。每个面板三部分：任务从哪来、怎样判分、哪些题留下。
 * 真实仓库和合成 bug 两个面板是写死的文字；程序生成和自我出题两个面板的题和数按 solutions/rl-gym/env_scaling.py
 * 同一套算法算出：生成器、verifier、玩具解题者、过滤的区间，和 Absolute Zero 给出题者的奖励。
 */

export const ES_KINDS = ['repo', 'bug', 'gen', 'self'] as const;
export type EsKind = (typeof ES_KINDS)[number];

const M = 65537;
/** 玩具解题者每一步算错的概率（百分比） */
export const ES_SLIP = 15;

/** x ← (75x + 74) mod 65537，种子先乘 40503 打散；和 env_scaling.py 的 Lcg 一样 */
export class EsLcg {
  x: number;
  constructor(seed: number) {
    this.x = (seed * 40503) % M;
  }
  below(n: number): number {
    this.x = (75 * this.x + 74) % M;
    return this.x % n;
  }
}

export type EsOp = '+' | '-' | '*';
export interface EsTask {
  seed: number;
  x: number;
  ops: [EsOp, number][];
  answer: number;
}

const SYM: Record<EsOp, string> = { '+': '+', '-': '−', '*': '×' };
const OPS: EsOp[] = ['+', '-', '*'];
export const esApply = (v: number, op: EsOp, a: number) => (op === '+' ? v + a : op === '-' ? v - a : v * a);

/** 生成器：种子决定起点和每一步的运算，难度就是步数；乘法只乘 2 或 3，加减 1 到 9 */
export function esMakeTask(seed: number, difficulty: number): EsTask {
  if (!Number.isInteger(difficulty) || difficulty < 1) throw new Error('difficulty must be an integer >= 1');
  const rng = new EsLcg(seed);
  const x = 1 + rng.below(9);
  const ops: [EsOp, number][] = [];
  for (let i = 0; i < difficulty; i++) {
    const op = OPS[rng.below(3)];
    ops.push([op, op === '*' ? 2 + rng.below(2) : 1 + rng.below(9)]);
  }
  const answer = ops.reduce((v, [op, a]) => esApply(v, op, a), x);
  return { seed, x, ops, answer };
}

/** 题面：「6 +6 −1 ×2 ×2 = ?」 */
export const esPrompt = (t: EsTask) => [String(t.x), ...t.ops.map(([op, a]) => `${SYM[op]}${a}`)].join(' ') + ' = ?';

/** 参考解：每一步的结果 */
export function esReference(t: EsTask): number[] {
  const steps: number[] = [];
  let v = t.x;
  for (const [op, a] of t.ops) {
    v = esApply(v, op, a);
    steps.push(v);
  }
  return steps;
}

/** verifier：题面里的减号「−」（\u2212）也当负号，取回答里的最后一个整数，和答案比 */
export function esVerify(t: EsTask, response: string): 0 | 1 {
  const nums = response.replace(/\u2212/g, '-').match(/-?\d+/g);
  return nums !== null && Number(nums[nums.length - 1]) === t.answer ? 1 : 0;
}

/** 玩具解题者：每一步有 ES_SLIP% 的概率多算 1 */
export function esToySolve(t: EsTask, rng: EsLcg): string {
  let v = t.x;
  for (const [op, a] of t.ops) {
    v = esApply(v, op, a);
    if (rng.below(100) < ES_SLIP) v += 1;
  }
  return `答案是 ${v}`;
}

/** 解题者答 n 次，数答对几次；它的伪随机数从 10000 + 种子开始 */
export function esPassCount(t: EsTask, n = 10): number {
  const rng = new EsLcg(10000 + t.seed);
  let k = 0;
  for (let i = 0; i < n; i++) k += esVerify(t, esToySolve(t, rng));
  return k;
}

/** 两道过滤：参考解要能过 verifier，答对的次数在 lo 到 hi 之间（两端都算） */
export function esKeep(t: EsTask, k: number, lo = 3, hi = 7): boolean {
  const ref = esReference(t);
  return esVerify(t, String(ref[ref.length - 1])) === 1 && lo <= k && k <= hi;
}

/** Absolute Zero 给出题者的奖励：n 次全错是 0，否则是 1 减去答对的比例 */
export const esLearnability = (k: number, n: number) => (k === 0 ? 0 : 1 - k / n);

/** 程序生成面板：同一个种子的三个难度，解题者各答 10 次，对 3 到 7 次的留下 */
export const ES_GEN = { seed: 16, difficulties: [1, 4, 8], n: 10, lo: 3, hi: 7 } as const;
/** 自我出题面板：解题者答 8 次（Absolute Zero 估一道题的正确率用 8 个样本），三道题各答对几次 */
export const ES_SELF = { n: 8, ks: [8, 3, 0] } as const;

export interface EsItem {
  what: string;
  tag: string;
  ok: boolean;
  /** 程序生成的题面写成等宽字 */
  mono?: boolean;
}
export interface EsPanel {
  src: string;
  verify: string;
  rule?: string;
  items: EsItem[];
}

export const esFmt = (x: number) => String(Number(x.toFixed(3)));

export function esGenItems(): EsItem[] {
  const { seed, difficulties, n, lo, hi } = ES_GEN;
  return difficulties.map((d) => {
    const t = esMakeTask(seed, d);
    const k = esPassCount(t, n);
    const ok = esKeep(t, k, lo, hi);
    const why = ok ? '留下' : k > hi ? '太简单' : '太难';
    return { what: esPrompt(t), tag: `对 ${k} 次，${why}`, ok, mono: true };
  });
}

export function esSelfItems(): EsItem[] {
  const { n, ks } = ES_SELF;
  return ks.map((k) => {
    const r = esLearnability(k, n);
    return { what: k === n ? `${n} 次全对` : k === 0 ? '全错' : `对 ${k} 次`, tag: `奖励 ${esFmt(r)}`, ok: r > 0 };
  });
}

export function esPanel(kind: EsKind): EsPanel {
  switch (kind) {
    case 'repo':
      return {
        src: '真实的 issue 和修复它的提交，仓库停在修复之前',
        verify: '提交里的测试：修复前失败、修复后通过',
        items: [
          { what: '有测试修复前失败、修复后通过', tag: '留下', ok: true },
          { what: '没有哪条测试由失败变通过', tag: '扔掉', ok: false },
          { what: '依赖装不上，测试跑不起来', tag: '扔掉', ok: false },
        ],
      };
    case 'bug':
      return {
        src: '测试全过的仓库，改坏一个函数',
        verify: '仓库原有的测试',
        items: [
          { what: '改坏以后有测试失败', tag: '留下', ok: true },
          { what: '改坏以后测试还是全过', tag: '扔掉', ok: false },
        ],
      };
    case 'gen':
      return {
        src: '生成器：种子和难度（步数）',
        verify: '取回答里最后一个整数，和答案比',
        rule: `解题者答 ${ES_GEN.n} 次，对 ${ES_GEN.lo} 到 ${ES_GEN.hi} 次的留下`,
        items: esGenItems(),
      };
    case 'self':
      return {
        src: '模型写程序和输入',
        verify: '代码执行器算出输出，和解题者的答案比',
        rule: `解题者答 ${ES_SELF.n} 次，奖励给出题者`,
        items: esSelfItems(),
      };
  }
}
