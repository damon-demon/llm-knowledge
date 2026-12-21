import {
  WD_E,
  WD_ETA_NAMES,
  WD_ETAS,
  WD_EVERY,
  WD_INIT,
  WD_LAMS,
  WD_MODES,
  WD_R0,
  WD_STEPS,
  WD_WINDOW,
  WDX,
  wdDecay,
  wdEquilibrium,
  wdNorm,
  wdReadouts,
  wdShare,
  wdxK,
  wdxNorm,
  wdxShare,
  wdxT,
} from '../../lib/weight-decay';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const S_TICKS: readonly (readonly [number, string])[] = [
  [0, '0'],
  [0.5, '0.5'],
  [1, '1'],
];
const N_TICKS: readonly (readonly [number, string])[] = [
  [1, '1'],
  [0.1, '0.1'],
  [0.01, '0.01'],
];
const K_TICKS = [0, 5000, 10000];
const sharePoints = (s: number[]) => s.map((y, i) => `${wdxK(i * WD_EVERY)},${wdxShare(y)}`).join(' ');
const normPoints = (r: number[]) => r.map((y, i) => `${wdxT(i * WD_EVERY)},${wdxNorm(y)}`).join(' ');

/**
 * 左边：回看 k 步时这 k 步的更新在指数移动平均里一共占多少（1 − (1 − d)^k），横的虚线是 1 − 1/e，圆点是曲线在 k = τ = 1/d 碰到它的地方（τ 比训练步数长时不画）。
 * 右边：每个坐标的均方根从 0.02 起走 10000 步（对数轴），横的虚线是平衡值。
 * 联动 key：tau（1 − 1/e 的虚线、圆点和第一行读数 ↔ adamw.py 里 timescale 的 return）、decay（左边的曲线和第二行读数 ↔ adamw_step 里衰减的一行）、
 * norm（右边的曲线、平衡值的虚线和第三行读数 ↔ equilibrium_rms 的 return）。
 * 图例没有 key，三对各讲一两组：实线是两条曲线（decay、norm），虚线是 1 − 1/e 和平衡值（tau、norm），圆点是 k = τ（tau）；点亮的组里没有它讲的东西时，那一对变淡。
 */
export function DecayPlot({ ei, li, mode }: { ei: number; li: number; mode: number }) {
  const eta = WD_ETAS[ei];
  const lam = WD_LAMS[li];
  const d = wdDecay(eta, lam, mode);
  const share = wdShare(d);
  const norm = wdNorm(eta, d);
  const eq = wdEquilibrium(eta, d);
  const rd = wdReadouts(eta, lam, mode);
  const tau = 1 / d;
  const ye = wdxShare(WD_E);
  const yq = wdxNorm(eq);
  const left = WDX.LX + WDX.PW;
  const right = WDX.RX + WDX.PW;
  return (
    <div className="wdx" data-eta={eta} data-lam={lam} data-mode={mode}>
      <Board
        width={WDX.W}
        height={WDX.H}
        label={`衰减${rd.mode}、η = ${WD_ETA_NAMES[ei]}、λ = ${lam}：τ = ${rd.tau} 步，最后 ${WD_WINDOW} 步的更新占 ${rd.last}，初始化还剩 ${rd.init}；每个坐标的均方根从 0.020 走到 ${rd.end}，平衡值 ${rd.eq}`}
      >
        <text className="wdx__title" x={WDX.LX} y={WDX.PY - 6}>
          回看 k 步的更新占多少
        </text>
        <text className="wdx__title" x={WDX.RX} y={WDX.PY - 6}>
          每个坐标的均方根（对数轴）
        </text>
        <rect className="wdx__frame" x={WDX.LX} y={WDX.PY} width={WDX.PW} height={WDX.PH} />
        {S_TICKS.map(([s, t]) => (
          <g key={t}>
            <line className="wdx__grid" x1={WDX.LX} y1={wdxShare(s)} x2={left} y2={wdxShare(s)} />
            <text className="wdx__ytick" x={WDX.LX - 3} y={wdxShare(s) + 3} textAnchor="end">
              {t}
            </text>
          </g>
        ))}
        {K_TICKS.map((k) => (
          <text key={`k${k}`} className="wdx__tick" x={wdxK(k)} y={WDX.TICK_Y} textAnchor="middle">
            {String(k)}
          </text>
        ))}
        <text className="wdx__tick" x={WDX.LX + WDX.PW / 2} y={WDX.TICK_Y + 11} textAnchor="middle">
          回看的步数 k
        </text>
        <g className="wdx__share" data-hl="decay">
          <polyline className="wdx__hitline" points={sharePoints(share)} />
          <polyline className="wdx__line" points={sharePoints(share)} />
        </g>
        <g className="wdx__tau" data-hl="tau">
          <line className="wdx__hitline" x1={WDX.LX} y1={ye} x2={left} y2={ye} />
          <line className="wdx__ref" x1={WDX.LX} y1={ye} x2={left} y2={ye} />
          {tau <= WD_STEPS && <circle className="wdx__dot" cx={wdxK(tau)} cy={ye} r={2.5} />}
        </g>
        <rect className="wdx__frame" x={WDX.RX} y={WDX.PY} width={WDX.PW} height={WDX.PH} />
        {N_TICKS.map(([r, t]) => (
          <g key={t}>
            <line className="wdx__grid" x1={WDX.RX} y1={wdxNorm(r)} x2={right} y2={wdxNorm(r)} />
            <text className="wdx__ytick" x={WDX.RX - 3} y={wdxNorm(r) + 3} textAnchor="end">
              {t}
            </text>
          </g>
        ))}
        {K_TICKS.map((t) => (
          <text key={`t${t}`} className="wdx__tick" x={wdxT(t)} y={WDX.TICK_Y} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="wdx__tick" x={WDX.RX + WDX.PW / 2} y={WDX.TICK_Y + 11} textAnchor="middle">
          步数
        </text>
        <g className="wdx__norm" data-hl="norm">
          <line className="wdx__hitline" x1={WDX.RX} y1={yq} x2={right} y2={yq} />
          <polyline className="wdx__hitline" points={normPoints(norm)} />
          <line className="wdx__ref" x1={WDX.RX} y1={yq} x2={right} y2={yq} />
          <polyline className="wdx__line" points={normPoints(norm)} />
        </g>
        <g className="wdx__key">
          <g className="wdx__pair wdx__pair--line">
            <line className="wdx__swatch wdx__line" x1={4} y1={WDX.LEGEND_Y - 3} x2={16} y2={WDX.LEGEND_Y - 3} />
            <text className="wdx__name" x={20} y={WDX.LEGEND_Y}>
              当前设定
            </text>
          </g>
          <g className="wdx__pair wdx__pair--ref">
            <line className="wdx__swatch wdx__ref" x1={74} y1={WDX.LEGEND_Y - 3} x2={86} y2={WDX.LEGEND_Y - 3} />
            <text className="wdx__name" x={90} y={WDX.LEGEND_Y}>
              1 − 1/e 和平衡值
            </text>
          </g>
          <g className="wdx__pair wdx__pair--dot">
            <circle className="wdx__swatch wdx__dot" cx={182} cy={WDX.LEGEND_Y - 3} r={2.5} />
            <text className="wdx__name" x={188} y={WDX.LEGEND_Y}>
              k = τ
            </text>
          </g>
        </g>
      </Board>
      <div className="wdx__read">
        <p className="wdx__row-read" data-hl="tau">
          {`时间尺度 τ = ${mode === 0 ? '1/(ηλ)' : '1/(10⁻³λ)'} = `}
          <b data-v="tau">{`${rd.tau}\u00a0步`}</b>
          {'，是训练步数的 '}
          <b data-v="ratio">{rd.ratio}</b>
          {'\u00a0倍'}
        </p>
        <p className="wdx__row-read" data-hl="decay">
          {`最后 ${WD_WINDOW}\u00a0步的更新在指数移动平均里占 `}
          <b data-v="last">{rd.last}</b>
          {'，初始化还剩 '}
          <b data-v="init">{rd.init}</b>
        </p>
        <p className="wdx__row-read" data-hl="norm">
          {'每个坐标的均方根从 0.020 走到 '}
          <b data-v="end">{rd.end}</b>
          {'，平衡值是 '}
          <b data-v="eq">{rd.eq}</b>
        </p>
      </div>
    </div>
  );
}

/** 三个滑块：学习率 η、λ、衰减乘不乘学习率；导出给单元测试核对 */
export const WD_PARAMS = [
  { key: 'e', label: '学习率 η', min: 0, max: WD_ETAS.length - 1, initial: WD_INIT.eta, format: (v: number) => WD_ETA_NAMES[v] },
  { key: 'l', label: 'λ', min: 0, max: WD_LAMS.length - 1, initial: WD_INIT.lam, format: (v: number) => String(WD_LAMS[v]) },
  { key: 'm', label: '衰减', min: 0, max: 1, initial: WD_INIT.mode, format: (v: number) => WD_MODES[v] },
];

export default function WeightDecayExplorer() {
  return (
    <Explorable label="AdamW 的 weight decay：拖动学习率 η 和 λ、切换衰减乘不乘学习率，看过去的更新在指数移动平均里占多少、范数怎样走到平衡值" params={WD_PARAMS}>
      {({ e, l, m }) => (
        <>
          <DecayPlot ei={e} li={l} mode={m} />
          <p className="wdx__note">
            {`示意：学习率不变、没有 warmup，训练 ${WD_STEPS} 步。衰减照 torch 2.12.0、2.15.0 的 AdamW 写成每步先把权重乘上 1 − d：「${WD_MODES[0]}」时 d = ηλ；「${WD_MODES[1]}」时 d = 10⁻³λ，像 1711.05101 的算法 2 那样衰减不乘学习率（那里只乘日程的系数，这里学习率不变），系数取成 η = 10⁻³ 时两种写法一样。照 2405.13698，权重可以看成初始化和过去每一步更新的指数加权平均，回看 k 步，这 k 步一共占 1 − (1 − d)ᵏ（左边的曲线），剩下的是初始化和更早的更新；横的虚线是 1 − 1/e ≈ 63.2%，曲线在 k = τ = 1/d 碰到它（圆点，τ 比训练步数长时不画）。右边照 2305.17212 的随机游走：每步的更新互不相关、和权重垂直（该文假设权重尺度不变），每个坐标的大小是 η（忽略 ε、偏差修正和动量），每个坐标的均方根从 ${WD_R0} 起按 r² ← (1 − d)² r² + η² 走，横的虚线是平衡值 η/√(2d − d²)，d = ηλ 时就是 √(η/(2λ − ηλ²))。图里的数都由这个设定精确算出，不是在真实模型上测的。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
