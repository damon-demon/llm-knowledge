/**
 * pretraining-distillation 页 Compare 的四个面板：同一个位置（上文「今天天气很」）上四种训练目标。
 * 老师在 10 个 token 上的概率 p_T 是编的；数据里下一个 token 是「热」（老师给它 0.25，排第二）。
 * 四种目标：one-hot（只认数据里的 token）、完整的老师分布、只留老师的前 K 个再归一化、前 K 个照抄再把剩下的概率合成一个「其余」桶。
 * 损失都对学生的 logits z_S 求，学生的分布 p_S = softmax(z_S) 在整个词表上；温度 τ = 1。
 */
export type KdKind = 'hard' | 'soft' | 'renorm' | 'rest';
export const KD_KINDS: readonly KdKind[] = ['hard', 'soft', 'renorm', 'rest'];
export const KD_NAMES: Record<KdKind, string> = { hard: 'one-hot', soft: '完整分布', renorm: 'top-K 归一化', rest: 'top-K 加其余' };

export const KD_TOKENS = ['好', '热', '冷', '闷', '差', '晴', '干', '怪', '糟', '美'] as const;
/** 老师的分布（和为 1，从大到小） */
export const KD_TEACHER = [0.4, 0.25, 0.12, 0.08, 0.05, 0.04, 0.03, 0.015, 0.01, 0.005];
/** 数据里的下一个 token：「热」 */
export const KD_Y = 1;
/** 面板里只留前 3 个；维度表按真实的设置算：25 万词表、K = 64、4 字节的下标加 2 字节的概率 */
export const KD_K = 3;
export const KD_VOCAB = 250_000;
export const KD_TABLE_K = 64;
export const KD_IDX_BYTES = 4;
export const KD_PROB_BYTES = 2;

const sum = (v: number[]) => v.reduce((a, b) => a + b, 0);

export function kdSoftmax(z: number[]): number[] {
  const m = Math.max(...z);
  const e = z.map((x) => Math.exp(x - m));
  const s = sum(e);
  return e.map((x) => x / s);
}

/** 老师概率最大的前 k 个 token 的下标（从大到小） */
export function kdTopK(p: number[], k: number): number[] {
  if (!(Number.isInteger(k) && k >= 1 && k <= p.length)) throw new Error(`k = ${k}`);
  return p
    .map((x, i) => [x, i] as const)
    .sort((a, b) => b[0] - a[0] || a[1] - b[1])
    .slice(0, k)
    .map(([, i]) => i);
}

/** 前 k 个之和 S（老师留下的质量），剩下的 1 − S 是「其余」桶 */
export function kdKept(p: number[], k: number): number {
  return sum(kdTopK(p, k).map((i) => p[i]));
}

/** 训练目标在 10 个 token 上的分布；rest 的「其余」桶不在这 10 个里，由 kdRestMass 给出 */
export function kdTarget(kind: KdKind, pT = KD_TEACHER, k = KD_K, y = KD_Y): number[] {
  if (kind === 'hard') return pT.map((_, i) => (i === y ? 1 : 0));
  if (kind === 'soft') return [...pT];
  const top = new Set(kdTopK(pT, k));
  const s = kdKept(pT, k);
  if (kind === 'renorm') return pT.map((x, i) => (top.has(i) ? x / s : 0));
  return pT.map((x, i) => (top.has(i) ? x : 0));
}

/** 「其余」桶：rest 的目标给它 1 − S，其余三种没有这个桶 */
export function kdRestMass(kind: KdKind, pT = KD_TEACHER, k = KD_K): number {
  return kind === 'rest' ? 1 - kdKept(pT, k) : 0;
}

/**
 * 损失（逐 token 的 KL，加上和 z_S 无关的常数以后最小值是 0）：
 * hard 是交叉熵 −log p_S(y)；soft 是 KL(p_T ‖ p_S)；renorm 是 KL(q̃ ‖ p_S)，q̃ 是归一化后的前 k 个，学生不归一化；
 * rest 是前 k 个照抄的 KL 项加上桶的一项 r_T log(r_T / r_S)，r_T、r_S 是老师、学生在前 k 个以外的质量。
 */
export function kdLoss(kind: KdKind, zS: number[], pT = KD_TEACHER, k = KD_K, y = KD_Y): number {
  const pS = kdSoftmax(zS);
  const q = kdTarget(kind, pT, k, y);
  let l = 0;
  for (let i = 0; i < q.length; i++) if (q[i] > 0) l += q[i] * Math.log(q[i] / pS[i]);
  if (kind === 'rest') {
    const top = new Set(kdTopK(pT, k));
    const rT = kdRestMass(kind, pT, k);
    const rS = sum(pS.filter((_, i) => !top.has(i)));
    if (rT > 0) l += rT * Math.log(rT / rS);
  }
  return l;
}

/**
 * 对学生 logits 的梯度（推导见页面的「推导」一节）：
 * hard、soft、renorm 都是 p_S − 目标；rest 在前 k 个上是 p_S − p_T，前 k 个以外是 p_S·(1 − r_T/r_S)。
 */
export function kdGrad(kind: KdKind, zS: number[], pT = KD_TEACHER, k = KD_K, y = KD_Y): number[] {
  const pS = kdSoftmax(zS);
  const q = kdTarget(kind, pT, k, y);
  if (kind !== 'rest') return pS.map((p, i) => p - q[i]);
  const top = new Set(kdTopK(pT, k));
  const rT = kdRestMass(kind, pT, k);
  const rS = sum(pS.filter((_, i) => !top.has(i)));
  return pS.map((p, i) => (top.has(i) ? p - pT[i] : p * (1 - rT / rS)));
}

/** 学生已经等于老师（z_S = log p_T）时梯度各分量的绝对值之和 */
export function kdGradAtTeacher(kind: KdKind): number {
  return sum(kdGrad(kind, KD_TEACHER.map(Math.log)).map(Math.abs));
}

/** 离线存老师的前 k 个：每个 token 存 k 个下标和 k 个概率 */
export function kdStorageBytes(tokens: number, k: number, idxBytes = KD_IDX_BYTES, probBytes = KD_PROB_BYTES): number {
  return tokens * k * (idxBytes + probBytes);
}

/** 存整个词表的概率：下标就是位置，不用存 */
export function kdFullBytes(tokens: number, vocab = KD_VOCAB, probBytes = KD_PROB_BYTES): number {
  return tokens * vocab * probBytes;
}

/** 字节数按 1000 进位：384 → '384 B'，500000 → '500 KB' */
export function kdFmtBytes(b: number): string {
  if (b < 1000) return `${b} B`;
  if (b < 1e6) return `${Number((b / 1e3).toPrecision(3))} KB`;
  return `${Number((b / 1e6).toPrecision(3))} MB`;
}

/** 两位小数，去掉末尾的 0：1.5、0.46、0 */
export const kdFmt = (x: number) => String(Number(x.toFixed(2)));

export interface KdPanel {
  kind: KdKind;
  /** 10 个 token 上的目标 */
  target: number[];
  rest: number;
  /** 图里要存几个概率（玩具的 10 个 token、K = 3） */
  stored: number;
  /** 学生等于老师时的梯度（绝对值之和） */
  grad: string;
}

export function kdPanel(kind: KdKind): KdPanel {
  const stored = kind === 'hard' ? 0 : kind === 'soft' ? KD_TEACHER.length : KD_K;
  return { kind, target: kdTarget(kind), rest: kdRestMass(kind), stored, grad: kdFmt(kdGradAtTeacher(kind)) };
}

/** 维度表「每个 token 存多少」一列 */
export function kdStorageCell(kind: KdKind): string {
  if (kind === 'hard') return '0（就是数据）';
  if (kind === 'soft') return kdFmtBytes(kdFullBytes(1));
  return kdFmtBytes(kdStorageBytes(1, KD_TABLE_K));
}

/** 几何：11 个槽，前 10 个是 token，最后一个是「其余」桶；纵轴 0 到 1 */
export const KDP = {
  W: 300,
  H: 122,
  X0: 26,
  SLOT: 24,
  BAR: 16,
  TOP: 8,
  PH: 84,
  /** token 的字的基线 */
  LABEL_Y: 106,
} as const;

const r2 = (x: number) => Math.round(x * 100) / 100;

/** 第 i 个槽的条的左边 */
export function kdpX(i: number): number {
  if (!(Number.isInteger(i) && i >= 0 && i <= 10)) throw new Error(`slot ${i}`);
  return KDP.X0 + i * KDP.SLOT + (KDP.SLOT - KDP.BAR) / 2;
}

/** 概率 p 的条：顶边 y 和高 h */
export function kdpBar(p: number): { y: number; h: number } {
  if (!(p >= 0 && p <= 1 + 1e-12)) throw new Error(`p = ${p}`);
  const h = r2(p * KDP.PH);
  return { y: r2(KDP.TOP + KDP.PH - h), h };
}
