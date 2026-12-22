import { AN_DECAY, AN_FLOOR, AN_WARMUP } from './anneal-recipes';

/**
 * lr-schedules 的图（示意）：四种学习率调度，和它们在一个带噪声的二次函数上的 loss 的期望。
 * 总共 LS_T = 1000 步，第 t 步（t = 0, 1, …, 999）用学习率 η_t，η_T 只是画图的终点。学习率按峰值归一化（峰值 η_max = 1）。
 * 四种调度都先线性预热 LS_WARMUP 步：t < W 时 η_t = (t + 1)/W，第 W − 1 步到峰值。
 * 预热、余弦的终点、WSD 的衰减段的初值读 src/lib/anneal-recipes.ts 的 AN_WARMUP（2%）、AN_FLOOR（10%）、AN_DECAY（20%），和 mid-training-annealing 的图一样，不另写一份。
 * const：预热以后一直是 1。cos：余弦从 1 降到 LS_FLOOR，η_t = floor + (1 − floor)·(1 + cos(π(t − W)/(T − W)))/2。
 * wsd：1 一直到第 T − D 步，最后 D 步线性降到 0，η_t = (T − t)/D。lin：预热结束就线性降到 0，η_t = (T − t)/(T − W)。
 * 二次函数（本页自己设的玩具）：5 个方向，曲率 h_i = 2^−1, 2^−3, …, 2^−9（每个是上一个的 1/4），起点每个方向都是 1，最低点在 0。
 * 每一步的随机梯度是 h_i x_i 加上零均值的噪声，方差是 σ² h_i（和曲率成正比）。
 * x_i 的均值 m 和方差 v 按 m ← (1 − η h) m、v ← (1 − η h)² v + η² σ² h 精确递推；loss 的期望 = Σ h (m² + v)/2，
 * 前一半 Σ h m²/2 叫偏差（离最低点还有多远），后一半 Σ h v/2 叫噪声；都除以起点的 loss Σ h/2，所以起点是 1。
 */
export type LsKind = 'const' | 'cos' | 'wsd' | 'lin';
export const LS_KINDS: readonly LsKind[] = ['const', 'cos', 'wsd', 'lin'];
export const LS_NAMES: Record<LsKind, string> = { const: '常数', cos: '余弦', wsd: 'WSD', lin: '线性降到 0' };
export const LS_T = 1000;
/** 预热的步数：AN_WARMUP 乘上总步数，20 步 */
export const LS_WARMUP = Math.round(AN_WARMUP * LS_T);
/** 余弦的终点：峰值的 AN_FLOOR（10%） */
export const LS_FLOOR = AN_FLOOR;
/** WSD 衰减段的四档步数（10% 到 50%） */
export const LS_DECAYS: readonly number[] = [100, 200, 300, 500];
/** 梯度噪声 σ² 的四档 */
export const LS_NOISES: readonly number[] = [0, 0.004, 0.02, 0.1];
/** 五个方向的曲率：2^−1, 2^−3, 2^−5, 2^−7, 2^−9 */
export const LS_CURV: readonly number[] = [0.5, 0.125, 0.03125, 0.0078125, 0.001953125];
/** 两个滑块的初值（都是档的序号，0 起）：衰减段取 AN_DECAY 乘上总步数（200 步，第 1 档），噪声 σ² = 0.02（第 2 档） */
export const LS_INIT = { d: LS_DECAYS.indexOf(Math.round(AN_DECAY * LS_T)), s: 2 } as const;

function checkKind(kind: string) {
  if (!(LS_KINDS as readonly string[]).includes(kind)) throw new Error(`the schedule is one of const, cos, wsd, lin, got ${kind}`);
}
function checkStep(t: number) {
  if (!(Number.isInteger(t) && t >= 0 && t <= LS_T)) throw new Error(`the step is an integer in [0, 1000], got ${t}`);
}
function checkDecay(d: number) {
  if (!LS_DECAYS.includes(d)) throw new Error(`the decay length is one of 100, 200, 300, 500, got ${d}`);
}
function checkNoise(s2: number) {
  if (!LS_NOISES.includes(s2)) throw new Error(`the noise is one of 0, 0.004, 0.02, 0.1, got ${s2}`);
}

/** 第 t 步的学习率（按峰值归一化），d 是 WSD 的衰减步数（别的调度用不到，也要是四档之一） */
export function lsLr(kind: LsKind, t: number, d: number): number {
  checkKind(kind);
  checkStep(t);
  checkDecay(d);
  const W = LS_WARMUP;
  if (t < W) return (t + 1) / W;
  if (kind === 'const') return 1;
  if (kind === 'cos') return LS_FLOOR + ((1 - LS_FLOOR) * (1 + Math.cos((Math.PI * (t - W)) / (LS_T - W)))) / 2;
  if (kind === 'wsd') return t < LS_T - d ? 1 : (LS_T - t) / d;
  return (LS_T - t) / (LS_T - W);
}

export interface LsRun {
  /** 走了 t 步以后的 loss 的期望（t = 0, 1, …, 长度），除以起点的 loss */
  loss: number[];
  bias: number;
  noise: number;
  /** 学习率曲线下的面积 Σ η_t（按峰值归一化，相当于用峰值走了多少步） */
  area: number;
}

/** 任意一串学习率在这个二次函数上的 loss 的期望：均值和方差逐步精确递推 */
export function lsNqm(lrs: readonly number[], s2: number): LsRun {
  if (lrs.length === 0) throw new Error('at least one step');
  for (const e of lrs) if (!(Number.isFinite(e) && e >= 0 && e <= 1)) throw new Error(`a learning rate in [0, 1], got ${e}`);
  if (!(Number.isFinite(s2) && s2 >= 0)) throw new Error(`the noise must be a non-negative finite number, got ${s2}`);
  const L0 = LS_CURV.reduce((s, h) => s + h, 0) / 2;
  const m = LS_CURV.map(() => 1);
  const v = LS_CURV.map(() => 0);
  const half = (xs: number[]) => LS_CURV.reduce((s, h, i) => s + h * xs[i], 0) / 2;
  const loss = [1];
  let area = 0;
  for (const e of lrs) {
    area += e;
    LS_CURV.forEach((h, i) => {
      const q = 1 - e * h;
      m[i] *= q;
      v[i] = q * q * v[i] + e * e * s2 * h;
    });
    loss.push((half(m.map((x) => x * x)) + half(v)) / L0);
  }
  return { loss, bias: half(m.map((x) => x * x)) / L0, noise: half(v) / L0, area };
}

/** 一种调度走完 1000 步 */
export function lsRun(kind: LsKind, d: number, s2: number): LsRun {
  checkKind(kind);
  checkDecay(d);
  checkNoise(s2);
  return lsNqm(
    Array.from({ length: LS_T }, (_, t) => lsLr(kind, t, d)),
    s2,
  );
}

const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
/** loss 的读数：0 写 0，别的写三位有效数字 a × 10⁻ᵏ，数和乘号之间是不换行的空格 */
export function lsFmt(x: number): string {
  if (!(x >= 0 && x < 0.1)) throw new Error(`a value in [0, 0.1), got ${x}`);
  if (x === 0) return '0';
  const [a, e] = x.toExponential(2).split('e');
  return `${a}\u00a0×\u00a010${[...String(Number(e))].map((c) => SUP[c]).join('')}`;
}
/** 面积的读数：最多两位小数，去掉末尾的 0（990.5、549.95、891） */
export function lsAreaFmt(x: number): string {
  if (!(x >= 0 && x <= LS_T)) throw new Error(`an area in [0, 1000], got ${x}`);
  return String(Number(x.toFixed(2)));
}

/** 衰减段那一档的写法：步数和占总步数的百分比，数和单位之间是不换行的空格 */
export function lsDecayLabel(di: number): string {
  const d = LS_DECAYS[di];
  if (d === undefined) throw new Error(`the decay switch is an integer in [0, 3], got ${di}`);
  return `${d}\u00a0步（${(100 * d) / LS_T}%）`;
}

export interface LsRow {
  area: string;
  loss: string;
  bias: string;
  noise: string;
}
/** 读数：滑块的两档写成文字，每种调度一行（面积、loss、偏差、噪声） */
export function lsReadouts(di: number, si: number): { decay: string; noise: string; rows: Record<LsKind, LsRow> } {
  const d = LS_DECAYS[di];
  const s2 = LS_NOISES[si];
  if (d === undefined) throw new Error(`the decay switch is an integer in [0, 3], got ${di}`);
  if (s2 === undefined) throw new Error(`the noise switch is an integer in [0, 3], got ${si}`);
  const rows = {} as Record<LsKind, LsRow>;
  for (const k of LS_KINDS) {
    const r = lsRun(k, d, s2);
    rows[k] = { area: lsAreaFmt(r.area), loss: lsFmt(r.bias + r.noise), bias: lsFmt(r.bias), noise: lsFmt(r.noise) };
  }
  return { decay: lsDecayLabel(di), noise: String(s2), rows };
}

export const LSX = {
  W: 400,
  H: 196,
  LX: 30,
  LW: 150,
  RX: 230,
  RW: 156,
  LOGMIN: -5,
  PY: 22,
  PH: 124,
  TICK_Y: 157,
  NAME_Y: 169,
  LEGEND_Y: 189,
} as const;

/** 左边：第 t 步的横坐标 */
export function lsxL(t: number): number {
  if (!(t >= 0 && t <= LS_T)) throw new Error(`a step in [0, 1000], got ${t}`);
  return Number((LSX.LX + (t * LSX.LW) / LS_T).toFixed(2));
}
/** 右边：第 t 步的横坐标 */
export function lsxR(t: number): number {
  if (!(t >= 0 && t <= LS_T)) throw new Error(`a step in [0, 1000], got ${t}`);
  return Number((LSX.RX + (t * LSX.RW) / LS_T).toFixed(2));
}
/** 左边：学习率（0 到 1）的纵坐标 */
export function lsxY(y: number): number {
  if (!(y >= 0 && y <= 1)) throw new Error(`a learning rate in [0, 1], got ${y}`);
  return Number((LSX.PY + (1 - y) * LSX.PH).toFixed(2));
}
/** 右边：以 10 为底的指数 e（−5 到 0）的纵坐标 */
export function lsxE(e: number): number {
  if (!(e >= LSX.LOGMIN && e <= 0)) throw new Error(`an exponent in [-5, 0], got ${e}`);
  return Number((LSX.PY + (e * LSX.PH) / LSX.LOGMIN).toFixed(2));
}
/** 左边的折线：第 0 步、预热的最后一步 W − 1，以后每 5 步一个点，到第 1000 步 */
export function lsCurveL(kind: LsKind, d: number): [number, number][] {
  const ts = [0, LS_WARMUP - 1, ...Array.from({ length: (LS_T - LS_WARMUP) / 5 + 1 }, (_, i) => LS_WARMUP + 5 * i)];
  return ts.map((t) => [t, lsLr(kind, t, d)]);
}
/** 右边的折线：每 5 步的 loss 的期望，返回 [t, 以 10 为底的对数] */
export function lsCurveR(kind: LsKind, d: number, s2: number): [number, number][] {
  const { loss } = lsRun(kind, d, s2);
  return Array.from({ length: LS_T / 5 + 1 }, (_, i) => [5 * i, Math.log10(loss[5 * i])]);
}
/**
 * 右边热区的剪切多边形：右边几条 loss 曲线挨得比热区（12 宽）还近，不剪的话后画的热区把先画的线整条盖住。
 * 同一个横坐标上，一条线的热区只到它和上下相邻那条线的正中间（最上面、最下面那条到画板的边），指针落在竖直方向上离它最近的那条线上；
 * 几条线在一个点上重合时，这一点归 order 里最后画的那条，别的线在这一点上没有热区。
 * curves 是四条折线的画板坐标（横坐标都一样），返回每条线的多边形：上边从左到右，下边从右到左，两头各往外多 6（热区宽度的一半，盖住圆头）。
 */
export function lsxCut(curves: Record<LsKind, readonly (readonly [number, number])[]>, order: readonly LsKind[]): Record<LsKind, string> {
  if (!(order.length === LS_KINDS.length && LS_KINDS.every((k) => order.includes(k)))) throw new Error(`the drawing order has each of const, cos, wsd, lin once, got ${order.join(', ')}`);
  const xs = curves.const.map(([x]) => x);
  if (xs.length === 0 || LS_KINDS.some((k) => curves[k].length !== xs.length || curves[k].some(([x], i) => x !== xs[i]))) throw new Error('the four curves need the same non-empty list of x coordinates');
  const r3 = (v: number) => Number(v.toFixed(3));
  const out = {} as Record<LsKind, string>;
  order.forEach((k, r) => {
    const top: number[] = [];
    const bot: number[] = [];
    xs.forEach((_, i) => {
      const y = curves[k][i][1];
      const ys = order.map((j) => curves[j][i][1]);
      if (ys.slice(r + 1).includes(y)) {
        top.push(y);
        bot.push(y);
        return;
      }
      top.push(r3(Math.max(0, ...ys.filter((v) => v < y).map((v) => (v + y) / 2))));
      bot.push(r3(Math.min(LSX.H, ...ys.filter((v) => v > y).map((v) => (v + y) / 2))));
    });
    const n = xs.length - 1;
    const pts = [[xs[0] - 6, top[0]], ...xs.map((x, i) => [x, top[i]]), [xs[n] + 6, top[n]], [xs[n] + 6, bot[n]], ...xs.map((x, i) => [x, bot[i]]).reverse(), [xs[0] - 6, bot[0]]];
    out[k] = pts.map(([x, y]) => `${r3(x)},${y}`).join(' ');
  });
  return out;
}
