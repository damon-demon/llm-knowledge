import {
  IMP_C,
  IMP_N,
  IMP_NAMES,
  IMP_PI,
  IMP_R,
  IMP_S,
  IMP_S_INIT,
  IMP_T_MAX,
  IMPX,
  impChi2,
  impCurves,
  impCX,
  impFmt,
  impHorizonPaths,
  impLog10Second,
  impLY,
  impMse,
  impMu,
  impOrdinary,
  impProdLog10,
  impProdText,
  impRatioText,
  impRY,
  impTHalf,
  impTruncated,
  impTX,
  impWeighted,
} from '../../lib/importance-sampling';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  s: number;
  C: number;
}

const vec = (v: number[]) => `(${v.map((x) => impFmt(x, 2)).join(', ')})`;

/**
 * 上面一条是 3 个回答的 π（空心的柱）和 μ（实心的柱），柱下写出 ρ = π/μ。
 * 左下是截到 C 以后 N 个样本平均的偏差平方（灰色虚线）、方差（灰色实线）和均方误差（主色），竖线是当前的 C；
 * 两条横线是不截断（灰色点线，对 E_π[R] 无偏，均方误差就是方差）和加权（主色虚线）的估计在 N 个样本时的均方误差。
 * 右下是 T 步连乘以后权重的方差（主色）和有效样本量的比例（灰色），纵轴是对数轴，超出的部分压在边上。
 * 联动 key：chi2（柱和 χ² 那一行读数 ↔ importance_sampling.py 里算 χ² 的一行）、ord（不截断的横线和读数 ↔ ordinary_is 的 return）、wis（加权的横线和读数 ↔ weighted_is 的 return）、
 * trunc（三条曲线和读数 ↔ truncate_weights 里取 min 的一行）、prod（连乘方差的曲线和读数 ↔ trajectory_weights 里连乘的一行）、ess（比例的曲线和读数 ↔ ess 的 return）。
 */
export function ImportancePlot({ s, C }: Props) {
  const mu = impMu(s);
  const chi2 = impChi2(IMP_PI, mu);
  const ord = impOrdinary(mu);
  const tr = impTruncated(mu, C);
  const m = impMse(mu, C);
  const wis = impWeighted(mu);
  const curves = impCurves(s);
  const hz = impHorizonPaths(chi2);
  const lg = impLog10Second(chi2, IMP_T_MAX);
  const prodLog = impProdLog10(chi2, IMP_T_MAX);
  const half = impTHalf(chi2);
  const bh = (p: number) => p * IMPX.BAR_H;
  return (
    <div className="isx" data-s={impFmt(s, 2)} data-c={impFmt(C, 2)}>
      <Board width={IMPX.W} height={IMPX.H} label={`偏移 s = ${impFmt(s, 2)}：χ² = ${impFmt(chi2, 4)}；截到 C = ${impFmt(C, 2)} 时 ${IMP_N} 个样本平均的均方误差 ${impFmt(m.mse, 4)}；${IMP_T_MAX} 步连乘的方差 ${impProdText(chi2, IMP_T_MAX)}`}>
        <text className="isx__title" x={IMPX.LX0 - 26} y={12}>
          π（空心）和 μ（实心）
        </text>
        <g className="isx__bars" data-hl="chi2">
          {IMP_NAMES.map((name, a) => {
            const x = IMPX.GROUP_X[a];
            return (
              <g key={name}>
                <rect className="isx__pi" x={x - IMPX.BAR_W - 1} y={IMPX.BAR_Y0 - bh(IMP_PI[a])} width={IMPX.BAR_W} height={bh(IMP_PI[a])} />
                <rect className="isx__mu" x={x + 1} y={IMPX.BAR_Y0 - bh(mu[a])} width={IMPX.BAR_W} height={bh(mu[a])} />
                <text className="isx__tick" x={x} y={IMPX.BAR_Y0 + 11} textAnchor="middle">
                  {`${name}${IMP_R[a] === 1 ? '（对）' : ''} ρ = ${impFmt(IMP_PI[a] / mu[a], 2)}`}
                </text>
              </g>
            );
          })}
        </g>
        <line className="isx__axis" x1={IMPX.LX0} y1={IMPX.BAR_Y0} x2={IMPX.RX1} y2={IMPX.BAR_Y0} />
        <text className="isx__title" x={IMPX.LX0 - 26} y={IMPX.Y1 - 10}>
          {`截到 C，${IMP_N} 个样本平均`}
        </text>
        <text className="isx__title" x={IMPX.RX0 - 26} y={IMPX.Y1 - 10}>
          T 步连乘
        </text>
        {[0, 0.1, 0.2].map((t) => (
          <g key={`l${t}`}>
            <line className="isx__grid" x1={IMPX.LX0} y1={impLY(t)} x2={IMPX.LX1} y2={impLY(t)} />
            <text className="isx__tick" x={IMPX.LX0 - 4} y={impLY(t) + 3} textAnchor="end">
              {String(t)}
            </text>
          </g>
        ))}
        {[-3, 0, 3].map((t) => (
          <g key={`r${t}`}>
            <line className="isx__grid" x1={IMPX.RX0} y1={impRY(t)} x2={IMPX.RX1} y2={impRY(t)} />
            <text className="isx__tick" x={IMPX.RX0 - 4} y={impRY(t) + 3} textAnchor="end">
              {t === 0 ? '1' : `10${t < 0 ? '⁻³' : '³'}`}
            </text>
          </g>
        ))}
        <line className="isx__axis" x1={IMPX.LX0} y1={IMPX.Y0} x2={IMPX.LX1} y2={IMPX.Y0} />
        <line className="isx__axis" x1={IMPX.RX0} y1={IMPX.Y0} x2={IMPX.RX1} y2={IMPX.Y0} />
        {[1, 2, 3].map((t) => (
          <text key={`c${t}`} className="isx__tick" x={impCX(t)} y={IMPX.Y0 + 11} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="isx__tick" x={IMPX.LX1} y={IMPX.Y0 + 21} textAnchor="end">
          C
        </text>
        {[1, 10, 100, 1000].map((t) => (
          <text key={`t${t}`} className="isx__tick" x={impTX(t)} y={IMPX.Y0 + 11} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="isx__tick" x={IMPX.RX1} y={IMPX.Y0 + 21} textAnchor="end">
          T
        </text>
        <line className="isx__now" x1={impCX(C)} y1={IMPX.Y1} x2={impCX(C)} y2={IMPX.Y0} />
        <g className="isx__ord" data-hl="ord">
          <line className="isx__hit" x1={IMPX.LX0} y1={impLY(ord.variance / IMP_N)} x2={IMPX.LX1} y2={impLY(ord.variance / IMP_N)} />
          <line className="isx__ref" x1={IMPX.LX0} y1={impLY(ord.variance / IMP_N)} x2={IMPX.LX1} y2={impLY(ord.variance / IMP_N)} />
        </g>
        <g className="isx__wis" data-hl="wis">
          <line className="isx__hit" x1={IMPX.LX0} y1={impLY(wis.mse)} x2={IMPX.LX1} y2={impLY(wis.mse)} />
          <line className="isx__ref isx__ref--wis" x1={IMPX.LX0} y1={impLY(wis.mse)} x2={IMPX.LX1} y2={impLY(wis.mse)} />
        </g>
        <g className="isx__trunc" data-hl="trunc">
          <path className="isx__hit" d={curves.hit} />
          <path className="isx__curve isx__curve--bias" d={curves.bias2} />
          <path className="isx__curve isx__curve--var" d={curves.variance} />
          <path className="isx__curve isx__curve--mse" d={curves.mse} />
          <circle className="isx__dot" cx={impCX(C)} cy={impLY(m.mse)} r={3.5} />
        </g>
        <g className="isx__prod" data-hl="prod">
          <path className="isx__hit" d={hz.prod} />
          <path className="isx__curve isx__curve--prod" d={hz.prod} />
          <circle className="isx__dot" cx={impTX(IMP_T_MAX)} cy={impRY(prodLog)} r={3} />
        </g>
        <g className="isx__ess" data-hl="ess">
          <path className="isx__hit" d={hz.ess} />
          <path className="isx__curve isx__curve--ess" d={hz.ess} />
          <circle className="isx__ring" cx={impTX(IMP_T_MAX)} cy={impRY(-lg)} r={3} />
        </g>
        <g className="isx__legend">
          <line className="isx__key isx__key--mse" x1={IMPX.LEGEND_X1} y1={IMPX.LEGEND_Y1} x2={IMPX.LEGEND_X1 + 14} y2={IMPX.LEGEND_Y1} />
          <text x={IMPX.LEGEND_X1 + 18} y={IMPX.LEGEND_Y1 + 3}>
            均方误差
          </text>
          <line className="isx__key isx__key--var" x1={IMPX.LEGEND_X1 + 66} y1={IMPX.LEGEND_Y1} x2={IMPX.LEGEND_X1 + 80} y2={IMPX.LEGEND_Y1} />
          <text x={IMPX.LEGEND_X1 + 84} y={IMPX.LEGEND_Y1 + 3}>
            方差
          </text>
          <line className="isx__key isx__key--bias" x1={IMPX.LEGEND_X1} y1={IMPX.LEGEND_Y2} x2={IMPX.LEGEND_X1 + 14} y2={IMPX.LEGEND_Y2} />
          <text x={IMPX.LEGEND_X1 + 18} y={IMPX.LEGEND_Y2 + 3}>
            偏差平方
          </text>
          <line className="isx__key isx__key--ref" x1={IMPX.LEGEND_X1 + 66} y1={IMPX.LEGEND_Y2} x2={IMPX.LEGEND_X1 + 80} y2={IMPX.LEGEND_Y2} />
          <text x={IMPX.LEGEND_X1 + 84} y={IMPX.LEGEND_Y2 + 3}>
            不截断
          </text>
          <line className="isx__key isx__key--wis" x1={IMPX.LEGEND_X1} y1={IMPX.LEGEND_Y3} x2={IMPX.LEGEND_X1 + 14} y2={IMPX.LEGEND_Y3} />
          <text x={IMPX.LEGEND_X1 + 18} y={IMPX.LEGEND_Y3 + 3}>
            加权（自归一化）
          </text>
          <line className="isx__key isx__key--prod" x1={IMPX.LEGEND_X2} y1={IMPX.LEGEND_Y1} x2={IMPX.LEGEND_X2 + 14} y2={IMPX.LEGEND_Y1} />
          <text x={IMPX.LEGEND_X2 + 18} y={IMPX.LEGEND_Y1 + 3}>
            连乘的方差
          </text>
          <line className="isx__key isx__key--ess" x1={IMPX.LEGEND_X2} y1={IMPX.LEGEND_Y2} x2={IMPX.LEGEND_X2 + 14} y2={IMPX.LEGEND_Y2} />
          <text x={IMPX.LEGEND_X2 + 18} y={IMPX.LEGEND_Y2 + 3}>
            有效样本量的比例
          </text>
        </g>
      </Board>
      <div className="isx__read mono">
        <p className="isx__row" data-hl="chi2">
          {`偏移 s = ${impFmt(s, 2)}：μ = ${vec(mu)}，χ²(π‖μ) = `}
          <b data-v="chi2">{impFmt(chi2, 4)}</b>
        </p>
        <p className="isx__row" data-hl="ord">
          {'不截断，一个样本：期望 '}
          <b data-v="ordmean">{impFmt(ord.mean, 3)}</b>
          {'，方差 '}
          <b data-v="ordvar">{impFmt(ord.variance, 3)}</b>
          {`；${IMP_N} 个平均以后 `}
          <b data-v="ordn">{impFmt(ord.variance / IMP_N, 4)}</b>
        </p>
        <p className="isx__row" data-hl="wis">
          {`加权（自归一化），${IMP_N} 个样本：期望 `}
          <b data-v="wmean">{impFmt(wis.mean, 3)}</b>
          {'，均方误差 '}
          <b data-v="wmse">{impFmt(wis.mse, 4)}</b>
        </p>
        <p className="isx__row" data-hl="trunc">
          {`截到 C = ${impFmt(C, 2)}：期望 `}
          <b data-v="tmean">{impFmt(tr.mean, 3)}</b>
          {'，偏差 '}
          <b data-v="bias">{impFmt(tr.bias, 3)}</b>
          {`；${IMP_N} 个平均以后均方误差 `}
          <b data-v="mse">{impFmt(m.mse, 4)}</b>
          {` = 偏差平方 ${impFmt(m.bias2, 4)} + 方差 ${impFmt(m.variance, 4)}`}
        </p>
        <p className="isx__row" data-hl="prod">
          {`T = ${IMP_T_MAX} 步连乘：权重的方差 (1 + χ²)^T − 1 = `}
          <b data-v="prod">{impProdText(chi2, IMP_T_MAX)}</b>
          {prodLog > IMPX.LOG_MAX ? '（超出纵轴，压在顶上）' : prodLog < IMPX.LOG_MIN ? '（压在底边）' : ''}
        </p>
        <p className="isx__row" data-hl="ess">
          {'有效样本量的比例 (1 + χ²)^−T = '}
          <b data-v="ess">{impRatioText(chi2, IMP_T_MAX)}</b>
          {-lg < IMPX.LOG_MIN ? '（压在底边）' : ''}
          {'；'}
          <b data-v="half">{half === Infinity ? '不会下降' : half < 1 ? '第 1 步就不到一半' : `T = ${impFmt(half, 1)} 时降到一半`}</b>
        </p>
      </div>
    </div>
  );
}

/** 拖动行为策略的偏移 s 和截断阈值 C，看 χ²、截断的偏差和方差，以及 T 步连乘以后的方差和有效样本量（importance-sampling 页「图示」） */
export default function ImportanceExplorer() {
  const n = Math.round((IMP_C.MAX - IMP_C.MIN) / IMP_C.STEP);
  return (
    <Explorable
      label="重要性权重的方差：拖动行为策略的偏移 s，看 χ² 和 T 步连乘以后的方差、有效样本量；拖动截断阈值 C，看偏差和方差怎样交换"
      params={[
        { key: 's', label: '行为策略的偏移 s', min: 0, max: IMP_S.length - 1, initial: IMP_S_INIT, format: (v) => impFmt(IMP_S[v], 2) },
        { key: 'C', label: '截断阈值 C', min: 0, max: n, initial: Math.round((IMP_C.INIT - IMP_C.MIN) / IMP_C.STEP), format: (v) => impFmt(IMP_C.MIN + v * IMP_C.STEP, 2) },
      ]}
    >
      {({ s, C }) => (
        <>
          <ImportancePlot s={IMP_S[s]} C={+(IMP_C.MIN + C * IMP_C.STEP).toFixed(2)} />
          <p className="isx__note">
            {`一道题、3 个回答 ${IMP_NAMES.join('、')}（一步生成完），只有 y₃ 对（reward 1）。要估计的是目标策略 π = ${vec(IMP_PI)} 下的 E_π[R] = 0.6，样本却来自行为策略 μ = (1 − s)π + s·(0.5, 0.3, 0.2)。一个样本的估计是 ρ(y)R(y)，截断时把 ρ 换成 min(ρ, C)；左下图是 ${IMP_N} 个样本取平均，偏差不变、方差除以 ${IMP_N}；加权的估计是 Σρ·R / Σρ。右下图假设 T 步里每一步都是同样的 π 和 μ、互相独立，权重连乘；有效样本量的比例按样本很多时的极限 1/E_μ[(Πρ)²] 算。读数按 3 个回答枚举，精确算出。示意。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
