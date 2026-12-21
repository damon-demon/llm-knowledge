/**
 * adamw-weight-decay 的图的设定（示意）：学习率不变、没有 warmup，训练 10000 步。
 * 衰减照 torch 2.12.0、2.15.0 的 AdamW 写成每步 θ ← (1 − d)θ − η u，「乘学习率」时 d = ηλ，「不乘学习率」时 d = η_ref λ（η_ref = 10⁻³，η = 10⁻³ 时两种写法一样）。
 * 范数照 2305.17212 的随机游走：每步的更新 u 互不相关、和权重垂直（该文假设权重尺度不变）、每个坐标的均方根是 1（忽略 ε、偏差修正和动量），每个坐标的均方根 r 满足 r² ← (1 − d)² r² + η²
 */
export const WD_STEPS = 10000;
export const WD_EVERY = 100;
export const WD_R0 = 0.02;
export const WD_EREF = 1e-3;
export const WD_WINDOW = 1000;
/** 左边那条横的虚线：回看 τ = 1/d 步时这 τ 步的更新大约占 1 − 1/e */
export const WD_E = 1 - Math.exp(-1);
/** 三个滑块的取值：学习率 η、λ 和「衰减」的两档 */
export const WD_ETAS: readonly number[] = [2.5e-4, 5e-4, 1e-3, 2e-3, 3e-3];
export const WD_ETA_NAMES: readonly string[] = ['2.5\u00a0×\u00a010⁻⁴', '5\u00a0×\u00a010⁻⁴', '10⁻³', '2\u00a0×\u00a010⁻³', '3\u00a0×\u00a010⁻³'];
export const WD_LAMS: readonly number[] = [0.01, 0.03, 0.1, 0.3, 1];
export const WD_MODES: readonly string[] = ['乘学习率', '不乘学习率'];
export const WD_INIT = { eta: 2, lam: 2, mode: 0 } as const;

function checkEta(eta: number) {
  if (!(eta > 0 && Number.isFinite(eta))) throw new Error(`the learning rate must be a positive finite number, got ${eta}`);
}
function checkLam(lam: number) {
  if (!(lam > 0 && Number.isFinite(lam))) throw new Error(`the weight decay must be a positive finite number, got ${lam}`);
}
function checkMode(mode: number) {
  if (!(mode === 0 || mode === 1)) throw new Error(`the decay switch is 0 or 1, got ${mode}`);
}
function checkD(d: number) {
  if (!(d > 0 && d < 1)) throw new Error(`the decay per step must be in (0, 1), got ${d}`);
}

/** 每步的衰减 d：「乘学习率」（torch 2.12.0、2.15.0 的写法）是 ηλ，「不乘学习率」是 η_ref λ */
export function wdDecay(eta: number, lam: number, mode: number): number {
  checkEta(eta);
  checkLam(lam);
  checkMode(mode);
  const d = mode === 0 ? eta * lam : WD_EREF * lam;
  checkD(d);
  return d;
}

/** 回看 k 步（k = 0, 100, …, 10000）时，这 k 步的更新在指数移动平均里一共占多少：1 − (1 − d)^k，逐步连乘 */
export function wdShare(d: number): number[] {
  checkD(d);
  const out = [0];
  let p = 1;
  for (let k = 1; k <= WD_STEPS; k++) {
    p *= 1 - d;
    if (k % WD_EVERY === 0) out.push(1 - p);
  }
  return out;
}

/** 每个坐标的均方根范数在第 0, 100, …, 10000 步的值：从 0.02 起，r² ← (1 − d)² r² + η² */
export function wdNorm(eta: number, d: number): number[] {
  checkEta(eta);
  checkD(d);
  let r2 = WD_R0 * WD_R0;
  const out = [WD_R0];
  for (let t = 1; t <= WD_STEPS; t++) {
    r2 = (1 - d) * (1 - d) * r2 + eta * eta;
    if (t % WD_EVERY === 0) out.push(Math.sqrt(r2));
  }
  return out;
}

/** 平衡时每个坐标的均方根：r² = (1 − d)² r² + η² 的不动点 η/√(2d − d²)；d = ηλ 时就是 √(η/(2λ − ηλ²)) */
export function wdEquilibrium(eta: number, d: number): number {
  checkEta(eta);
  checkD(d);
  return eta / Math.sqrt(2 * d - d * d);
}

/** 范数的写法：两位有效数字（0.0056、0.071、0.89） */
export function wdFix(x: number): string {
  if (!(x > 0 && x < 10)) throw new Error(`a norm in (0, 10), got ${x}`);
  if (x < 0.01) return x.toFixed(4);
  if (x < 0.1) return x.toFixed(3);
  if (x < 1) return x.toFixed(2);
  return x.toFixed(1);
}

/** 图下面的读数：时间尺度 τ = 1/d（步，取整）和它是训练步数的几倍，最后 1000 步的更新和初始化在指数移动平均里各占多少，范数的终点和平衡值 */
export function wdReadouts(eta: number, lam: number, mode: number) {
  const d = wdDecay(eta, lam, mode);
  const share = wdShare(d);
  const norm = wdNorm(eta, d);
  const total = share[WD_STEPS / WD_EVERY];
  const tau = 1 / d;
  return {
    mode: WD_MODES[mode],
    tau: tau.toFixed(0),
    ratio: (tau / WD_STEPS).toFixed(2),
    last: `${(100 * share[WD_WINDOW / WD_EVERY]).toFixed(1)}%`,
    init: `${(100 * (1 - total)).toFixed(1)}%`,
    end: wdFix(norm[WD_STEPS / WD_EVERY]),
    eq: wdFix(wdEquilibrium(eta, d)),
  };
}

/** 图的几何：左边是回看的步数（0 到 10000）对份量（0 到 1），右边是步数对范数的对数（10⁻²·⁵ 到 1） */
export const WDX = {
  W: 400,
  H: 176,
  LX: 36,
  RX: 230,
  PW: 150,
  PY: 22,
  PH: 108,
  TOP: 0,
  BOT: -2.5,
  TICK_Y: 145,
  LEGEND_Y: 171,
} as const;

/** 左边：回看 k 步的横坐标 */
export function wdxK(k: number): number {
  if (!(k >= 0 && k <= WD_STEPS)) throw new Error(`step ${k} out of range`);
  return Number((WDX.LX + (k * WDX.PW) / WD_STEPS).toFixed(2));
}
/** 左边：份量 s 的纵坐标 */
export function wdxShare(s: number): number {
  if (!(s >= 0 && s <= 1)) throw new Error(`a share in [0, 1], got ${s}`);
  return Number((WDX.PY + (1 - s) * WDX.PH).toFixed(2));
}
/** 右边：第 t 步的横坐标 */
export function wdxT(t: number): number {
  if (!(t >= 0 && t <= WD_STEPS)) throw new Error(`step ${t} out of range`);
  return Number((WDX.RX + (t * WDX.PW) / WD_STEPS).toFixed(2));
}
/** 右边：范数 r 的纵坐标，log₁₀ r 从 0 到 −2.5（出了这个范围报错） */
export function wdxNorm(r: number): number {
  if (!(r >= 10 ** WDX.BOT && r <= 1)) throw new Error(`a norm in [10^-2.5, 1], got ${r}`);
  return Number((WDX.PY + ((WDX.TOP - Math.log10(r)) * WDX.PH) / (WDX.TOP - WDX.BOT)).toFixed(2));
}
