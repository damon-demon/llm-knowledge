/**
 * dpo-variants 页「图示」的数据和几何：DPO、IPO、KTO、SimPO 的 loss 随 margin m 的变化。
 * 各面板的 m：DPO 是 β 乘上两个 log-ratio 之差，IPO 是不乘 β 的 log-ratio 之差 h，
 * KTO 是 β(r − z0)（单条回答的隐式 reward 减参考点），SimPO 是 β 乘上两个平均 log-prob 之差。
 */

export type DlpKind = 'dpo' | 'ipo' | 'kto' | 'simpo';
export const DLP_KINDS: readonly DlpKind[] = ['dpo', 'ipo', 'kto', 'simpo'];

/** IPO 的 τ（目标 1/(2τ) = 2）和 SimPO 的 γ */
export const DLP_TAU = 0.25;
export const DLP_GAMMA = 1;

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
/** log(1 + eˣ)，两边都不溢出 */
const softplus = (x: number) => (x > 0 ? x + Math.log1p(Math.exp(-x)) : Math.log1p(Math.exp(x)));

/** loss 随 m 的变化；KTO 的 bad = true 是坏的回答那条 */
export function dlpLoss(kind: DlpKind, m: number, bad = false): number {
  switch (kind) {
    case 'dpo':
      return softplus(-m); // −log σ(m)
    case 'ipo':
      return (m - 1 / (2 * DLP_TAU)) ** 2;
    case 'kto':
      return bad ? sigmoid(m) : 1 - sigmoid(m);
    case 'simpo':
      return softplus(-(m - DLP_GAMMA)); // −log σ(m − γ)
  }
}

export interface DlpSpec {
  /** 要不要 reference model */
  ref: boolean;
  /** 隐式 reward 用按长度平均的 log-prob（否则是整条回答求和） */
  len: boolean;
  /** 竖虚线：IPO 的目标 1/(2τ)、SimPO 的 γ */
  target?: { m: number; label: string };
  /** KTO 有好、坏两条曲线 */
  pair: boolean;
}

export const DLP_SPEC: Record<DlpKind, DlpSpec> = {
  dpo: { ref: true, len: false, pair: false },
  ipo: { ref: true, len: false, target: { m: 1 / (2 * DLP_TAU), label: '目标 2' }, pair: false },
  kto: { ref: true, len: false, pair: true },
  simpo: { ref: false, len: true, target: { m: DLP_GAMMA, label: 'γ = 1' }, pair: false },
};

/** 几何：m ∈ [−3, 4]，loss ∈ [0, 4.5]，超出上界的部分不画 */
export const DL = { W: 140, X0: 18, X1: 134, TOP: 12, PLOT_H: 84, X_MIN: -3, X_MAX: 4, Y_MAX: 4.5, STEP: 0.1 } as const;
export const DL_H = DL.TOP + DL.PLOT_H + 16;

const r2 = (v: number) => Number(v.toFixed(2));

export function dlX(m: number): number {
  if (m < DL.X_MIN - 1e-9 || m > DL.X_MAX + 1e-9) throw new Error(`m = ${m} is outside the plot`);
  return r2(DL.X0 + ((m - DL.X_MIN) / (DL.X_MAX - DL.X_MIN)) * (DL.X1 - DL.X0));
}

export function dlY(v: number): number {
  if (v < -1e-9 || v > DL.Y_MAX + 1e-9) throw new Error(`loss = ${v} is outside the plot`);
  return r2(DL.TOP + (1 - v / DL.Y_MAX) * DL.PLOT_H);
}

/** 曲线：每 0.1 取一个点；IPO 从曲线穿过上界的地方开始画 */
export function dlpPath(kind: DlpKind, bad = false): string {
  const start = kind === 'ipo' ? Math.max(DL.X_MIN, 1 / (2 * DLP_TAU) - Math.sqrt(DL.Y_MAX)) : DL.X_MIN;
  const xs = [start];
  const n = Math.round((DL.X_MAX - DL.X_MIN) / DL.STEP);
  for (let i = 0; i <= n; i++) {
    const m = DL.X_MIN + i * DL.STEP;
    if (m > start + 1e-9) xs.push(m);
  }
  return xs.map((m, i) => `${i === 0 ? 'M' : 'L'}${dlX(m)},${dlY(dlpLoss(kind, m, bad))}`).join(' ');
}
