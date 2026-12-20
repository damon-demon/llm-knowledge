/**
 * mid-training-annealing 页 Compare 的三个面板：同一条训练时间线上的三种做法（示意）。
 * 横轴 x 是训练进度（已训的 token 占总 token 的比例，0 到 1），纵轴是学习率，按峰值归一化（峰值 = 1）；三种做法都先预热前 2%。
 * cosine：预热以后余弦降到峰值的 10%，数据全程一种配比。
 * wsd：预热、恒定，最后 20% 线性降到 0，衰减一开始就换成退火的配比。
 * branch：和 wsd 同一条主线，另外在 50% 的 checkpoint 上分出 3 次短退火（各长 10%，学习率线性降到 0），每次混一份候选数据。
 * 这些数和 mid_training_annealing.py 的 FIG_* 是孪生：1000 步，预热 20 步、恒定 780 步、衰减 200 步，分叉在第 500 步、长 100 步。
 */
export type AnnealKind = 'cosine' | 'wsd' | 'branch';
export const AN_KINDS: readonly AnnealKind[] = ['cosine', 'wsd', 'branch'];
export const AN_NAMES: Record<AnnealKind, string> = { cosine: '单阶段余弦', wsd: 'WSD 退火换数据', branch: '分叉短退火' };

export const AN_WARMUP = 0.02;
/** 余弦的终点：峰值的 10% */
export const AN_FLOOR = 0.1;
/** WSD 的衰减段：最后 20% */
export const AN_DECAY = 0.2;
/** 分叉的 checkpoint 在 50% 处，每次短退火长 10%，一共 3 份候选数据 */
export const AN_BRANCH_AT = 0.5;
export const AN_BRANCH_LEN = 0.1;
export const AN_BRANCH_N = 3;

const inUnit = (x: number) => {
  if (!(x >= 0 && x <= 1)) throw new Error(`x = ${x} needs 0 ≤ x ≤ 1`);
};

/** 单阶段余弦：预热线性升到 1，之后余弦从 1 降到 AN_FLOOR */
export function anCosineLr(x: number): number {
  inUnit(x);
  if (x < AN_WARMUP) return x / AN_WARMUP;
  return AN_FLOOR + (1 - AN_FLOOR) * 0.5 * (1 + Math.cos((Math.PI * (x - AN_WARMUP)) / (1 - AN_WARMUP)));
}

/** WSD：预热线性升到 1，恒定，最后 AN_DECAY 线性降到 0 */
export function anWsdLr(x: number): number {
  inUnit(x);
  if (x < AN_WARMUP) return x / AN_WARMUP;
  if (x < 1 - AN_DECAY) return 1;
  return (1 - x) / AN_DECAY;
}

/** 分叉出去的一次短退火：从 AN_BRANCH_AT 的 checkpoint（学习率 1）开始，AN_BRANCH_LEN 里线性降到 0 */
export function anBranchLr(x: number): number {
  if (!(x >= AN_BRANCH_AT && x <= AN_BRANCH_AT + AN_BRANCH_LEN)) throw new Error(`x = ${x} is outside the branch`);
  return 1 - (x - AN_BRANCH_AT) / AN_BRANCH_LEN;
}

export type AnMix = 'main' | 'anneal' | 'cand';
export interface AnSeg {
  from: number;
  to: number;
  mix: AnMix;
}

/** 主线的数据：cosine 全程是预训练主体的配比，wsd 和 branch 在衰减段换成退火的配比 */
export function anBand(kind: AnnealKind): AnSeg[] {
  if (kind === 'cosine') return [{ from: 0, to: 1, mix: 'main' }];
  return [
    { from: 0, to: 1 - AN_DECAY, mix: 'main' },
    { from: 1 - AN_DECAY, to: 1, mix: 'anneal' },
  ];
}

/** 分叉的短退火各混的一份候选数据：只有 branch 有，每份一段 */
export function anCandidates(kind: AnnealKind): AnSeg[] {
  if (kind !== 'branch') return [];
  return Array.from({ length: AN_BRANCH_N }, () => ({ from: AN_BRANCH_AT, to: AN_BRANCH_AT + AN_BRANCH_LEN, mix: 'cand' as const }));
}

/** 数据在哪些位置换：cosine 不换，wsd 在衰减开始处，branch 还有分叉的 checkpoint */
export function anSwitches(kind: AnnealKind): number[] {
  if (kind === 'cosine') return [];
  if (kind === 'wsd') return [1 - AN_DECAY];
  return [AN_BRANCH_AT, 1 - AN_DECAY];
}

/**
 * 评估一份候选数据要多训多少，按一次完整训练的比例：
 * cosine 按单阶段的做法比，把候选数据混进去从头训一遍（从余弦中途的 checkpoint 另做一段降到 0 的短退火也行，Llama 3 就是这样，成本就和 branch 一样）；wsd 从恒定段最后的 checkpoint 重做一次衰减；branch 做一次短退火。
 */
export function anEvalCost(kind: AnnealKind): number {
  if (kind === 'cosine') return 1;
  if (kind === 'wsd') return AN_DECAY;
  return AN_BRANCH_LEN;
}

/** 百分数，取整：0.8 → '80%' */
export const anPct = (x: number) => `${Math.round(x * 100)}%`;

/** 几何：横轴 0 到 1 画在 X0 到 X1，学习率 0 到 1 画在 BASE 到 TOP；下面是主线的数据带和（只在 branch 里有）候选数据的三条 */
export const ANP = {
  W: 360,
  H: 110,
  X0: 22,
  X1: 350,
  TOP: 8,
  BASE: 60,
  BAND_Y: 66,
  BAND_H: 7,
  CAND_Y: 78,
  CAND_H: 4,
  CAND_GAP: 1.5,
  /** 横轴刻度的字的基线 */
  TICK_Y: 106,
} as const;

const r2 = (x: number) => Math.round(x * 100) / 100;

export function anpX(x: number): number {
  inUnit(x);
  return r2(ANP.X0 + x * (ANP.X1 - ANP.X0));
}

export function anpY(lr: number): number {
  if (!(lr >= 0 && lr <= 1 + 1e-12)) throw new Error(`lr = ${lr}`);
  return r2(ANP.BASE - lr * (ANP.BASE - ANP.TOP));
}

/** 第 j 份候选数据那一条的顶边 */
export function anpCandY(j: number): number {
  if (!(Number.isInteger(j) && j >= 0 && j < AN_BRANCH_N)) throw new Error(`candidate ${j}`);
  return r2(ANP.CAND_Y + j * (ANP.CAND_H + ANP.CAND_GAP));
}

/** 折线：在 [from, to] 上取 n 段，各点 (anpX(x), anpY(f(x))) */
export function anPath(f: (x: number) => number, from: number, to: number, n: number): string {
  if (!(Number.isInteger(n) && n >= 1)) throw new Error(`n = ${n}`);
  const pts = Array.from({ length: n + 1 }, (_, i) => (i === n ? to : from + ((to - from) * i) / n));
  return pts.map((x, i) => `${i === 0 ? 'M' : 'L'}${anpX(x)},${anpY(f(x))}`).join(' ');
}

export interface AnPanel {
  kind: AnnealKind;
  /** 没有联动的那一段学习率（预热和恒定段）；cosine 整条都在 cosine 里，这里是空串 */
  plain: string;
  /** 余弦（只在 cosine 里）或衰减段（wsd、branch）的学习率 */
  lit: string;
  /** 分叉的短退火（只在 branch 里） */
  ramp: string;
  band: AnSeg[];
  cands: AnSeg[];
  /** 横轴刻度 */
  ticks: number[];
  /** 读数：换数据的位置、评估一份数据要多训 */
  switchText: string;
  evalText: string;
}

export function anPanel(kind: AnnealKind): AnPanel {
  const sw = anSwitches(kind);
  const base = { kind, band: anBand(kind), cands: anCandidates(kind), ticks: [0, ...sw, 1], evalText: anPct(anEvalCost(kind)) };
  if (kind === 'cosine') {
    // 预热是一段直线，余弦段取 98 段
    const lit = `M${anpX(0)},${anpY(0)} ${anPath(anCosineLr, AN_WARMUP, 1, 98).replace(/^M/, 'L')}`;
    return { ...base, plain: '', lit, ramp: '', switchText: '不换' };
  }
  const plain = anPath(anWsdLr, 0, AN_WARMUP, 1) + ` L${anpX(1 - AN_DECAY)},${anpY(1)}`;
  const lit = anPath(anWsdLr, 1 - AN_DECAY, 1, 1);
  if (kind === 'wsd') return { ...base, plain, lit, ramp: '', switchText: `${anPct(1 - AN_DECAY)} 处` };
  return {
    ...base,
    plain,
    lit,
    ramp: anPath(anBranchLr, AN_BRANCH_AT, AN_BRANCH_AT + AN_BRANCH_LEN, 1),
    switchText: `${anPct(AN_BRANCH_AT)}（分叉）和 ${anPct(1 - AN_DECAY)} 处`,
  };
}
