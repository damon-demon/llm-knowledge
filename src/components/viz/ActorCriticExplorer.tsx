import {
  AC_OFFSET,
  AC_N,
  AC_SIGMA,
  AC_T,
  ACX,
  acBest,
  acCurves,
  acCX,
  acError,
  acFmt,
  acPath,
  acReturnText,
  acSub,
  acValue,
  acX,
  acY,
  acYMax,
} from '../../lib/actor-critic';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  offset: number;
  sigma: number;
  n: number;
}

/**
 * 上面是 8 步的链，主色的是 n 步回报用到的前 n 步 reward 和 V̂(sₙ)；下面是从 s₀ 出发的 n 步回报的偏差平方（灰色实线）、
 * 方差（灰色虚线）和均方误差（主色）随 n 的曲线，标着「最小」的空心圈是均方误差最小的 n，灰色的小圈是 n = 1（TD 目标），竖线和实心点是当前的 n。
 * 联动 key：td（n = 1 的点、它的读数 ↔ actor_critic.py 里算 TD 误差的一行）、nstep（链上主色的部分和当前 n 那一行 ↔ n_step_advantages 里算 n 步回报的一行）、
 * bias（偏差平方的曲线和读数 ↔ chain_error 里算偏差的一行）、var（方差的曲线和读数 ↔ chain_error 里算方差的一行）。
 */
export function ActorCriticPlot({ offset, sigma, n }: Props) {
  const cur = acError(n, offset, sigma);
  const curves = acCurves(offset, sigma);
  const best = acBest(offset, sigma);
  const yMax = acYMax(offset, sigma);
  const td = acError(1, offset, sigma);
  const mc = acError(AC_T, offset, sigma);
  const nodes = Array.from({ length: AC_T + 1 }, (_, t) => t);
  return (
    <div className="acx" data-offset={acFmt(offset, 1)} data-sigma={acFmt(sigma, 1)} data-n={n} data-ymax={yMax}>
      <Board width={ACX.W} height={ACX.H} label={`8 步的链，critic 的系统偏差 Δ = ${acFmt(offset, 1)}、噪声 σ = ${acFmt(sigma, 1)}：n = ${n} 步回报的均方误差 ${acFmt(cur.mse)}，均方误差最小的 n 是 ${best}`}>
        {nodes.slice(0, -1).map((t) => (
          <line key={`e${t}`} className="acx__edge" x1={acCX(t) + ACX.R} y1={ACX.CY} x2={acCX(t + 1) - ACX.R} y2={ACX.CY} />
        ))}
        <g className="acx__used" data-hl="nstep">
          <rect className="acx__hitbox" x={acCX(0) - ACX.R} y={ACX.CY - ACX.R - 2} width={acCX(n) - acCX(0) + 2 * ACX.R} height={2 * ACX.R + 24} />
          {nodes.slice(0, n).map((t) => (
            <line key={`u${t}`} className="acx__edge acx__edge--on" x1={acCX(t) + ACX.R} y1={ACX.CY} x2={acCX(t + 1) - ACX.R} y2={ACX.CY} />
          ))}
          <rect className="acx__critic" x={acCX(n) - 17} y={ACX.CY + ACX.R + 4} width={34} height={14} rx={3} />
          <text className="acx__clab" x={acCX(n)} y={ACX.CY + ACX.R + 14} textAnchor="middle">
            {n === AC_T ? '终点' : `V̂(s${acSub(n)})`}
          </text>
        </g>
        {nodes.map((t) => (
          <g key={`s${t}`}>
            <circle className={`acx__node${t === AC_T ? ' acx__node--end' : ''}`} cx={acCX(t)} cy={ACX.CY} r={ACX.R} />
            <text className="acx__slab" x={acCX(t)} y={ACX.CY + 3} textAnchor="middle">
              {`s${acSub(t)}`}
            </text>
          </g>
        ))}
        {[0, 0.5, 1].map((f) => (
          <g key={`y${f}`}>
            <line className="acx__grid" x1={ACX.X0} y1={acY(f * yMax, yMax)} x2={ACX.X1} y2={acY(f * yMax, yMax)} />
            <text className="acx__tick" x={ACX.X0 - 5} y={acY(f * yMax, yMax) + 3} textAnchor="end">
              {String(f * yMax)}
            </text>
          </g>
        ))}
        <line className="acx__axis" x1={ACX.X0} y1={ACX.Y0} x2={ACX.X1} y2={ACX.Y0} />
        {nodes.slice(1).map((k) => (
          <text key={`n${k}`} className="acx__tick" x={acX(k)} y={ACX.Y0 + 11} textAnchor="middle">
            {String(k)}
          </text>
        ))}
        <text className="acx__tick" x={ACX.X1 + 12} y={ACX.Y0 + 11} textAnchor="middle">
          n
        </text>
        <text className="acx__tick" x={acX(AC_T)} y={ACX.Y0 + 22} textAnchor="end">
          蒙特卡洛
        </text>
        <line className="acx__now" x1={acX(n)} y1={ACX.Y1} x2={acX(n)} y2={ACX.Y0} />
        <g className="acx__bias" data-hl="bias">
          <path className="acx__hit" d={acPath(curves.bias2, yMax)} />
          <path className="acx__curve" d={acPath(curves.bias2, yMax)} />
        </g>
        <g className="acx__var" data-hl="var">
          <path className="acx__hit" d={acPath(curves.variance, yMax)} />
          <path className="acx__curve" d={acPath(curves.variance, yMax)} />
        </g>
        <path className="acx__curve acx__mse" d={acPath(curves.mse, yMax)} />
        <g className="acx__td" data-hl="td">
          <circle className="acx__ring" cx={acX(1)} cy={acY(td.mse, yMax)} r={4.5} />
          <text className="acx__tick" x={acX(1)} y={ACX.Y0 + 22} textAnchor="start">
            TD 目标
          </text>
        </g>
        <circle className="acx__best" cx={acX(best)} cy={acY(curves.mse[best - 1], yMax)} r={6} />
        <text className="acx__lab" x={acX(best)} y={acY(curves.mse[best - 1], yMax) - 9} textAnchor="middle">
          最小
        </text>
        <circle className="acx__dot" cx={acX(n)} cy={acY(cur.mse, yMax)} r={3.5} />
        <g className="acx__legend">
          <line className="acx__key acx__key--bias" x1={ACX.LEGEND_X[0]} y1={ACX.LEGEND_Y} x2={ACX.LEGEND_X[0] + 14} y2={ACX.LEGEND_Y} />
          <text x={ACX.LEGEND_X[0] + 18} y={ACX.LEGEND_Y + 3}>
            偏差平方
          </text>
          <line className="acx__key acx__key--var" x1={ACX.LEGEND_X[1]} y1={ACX.LEGEND_Y} x2={ACX.LEGEND_X[1] + 14} y2={ACX.LEGEND_Y} />
          <text x={ACX.LEGEND_X[1] + 18} y={ACX.LEGEND_Y + 3}>
            方差
          </text>
          <line className="acx__key acx__key--mse" x1={ACX.LEGEND_X[2]} y1={ACX.LEGEND_Y} x2={ACX.LEGEND_X[2] + 14} y2={ACX.LEGEND_Y} />
          <text x={ACX.LEGEND_X[2] + 18} y={ACX.LEGEND_Y + 3}>
            均方误差 = 偏差平方 + 方差
          </text>
        </g>
      </Board>
      <div className="acx__read mono">
        <p className="acx__row" data-hl="nstep">
          {`n = ${n}：${acReturnText(n)} 的期望 `}
          <b data-v="mean">{acFmt(cur.mean)}</b>
          {`（V(s₀) = ${acValue(0)}），均方误差 `}
          <b data-v="mse">{acFmt(cur.mse)}</b>
        </p>
        <p className="acx__row" data-hl="bias">
          {'偏差 (8 − n)/8 · Δ = '}
          <b data-v="bias">{acFmt(cur.bias)}</b>
          {'，偏差平方 '}
          <b data-v="bias2">{acFmt(cur.bias * cur.bias)}</b>
        </p>
        <p className="acx__row" data-hl="var">
          {'方差 n/4 + ((8 − n)/8)²σ² = '}
          <b data-v="var">{acFmt(cur.variance)}</b>
        </p>
        <p className="acx__row" data-hl="td">
          {'TD 目标（n = 1）的均方误差 '}
          <b data-v="mse1">{acFmt(td.mse)}</b>
          {'，蒙特卡洛回报（n = 8，不用 critic）的 '}
          <b data-v="mse8">{acFmt(mc.mse)}</b>
        </p>
        <p className="acx__row">
          {'均方误差最小的 n：'}
          <b data-v="best">{best}</b>
          {'（均方误差 '}
          <b data-v="bestmse">{acFmt(curves.mse[best - 1])}</b>
          {'）'}
        </p>
      </div>
    </div>
  );
}

/** 拖动 critic 的系统偏差 Δ、噪声 σ 和 n，看 n 步回报的偏差平方、方差和均方误差随 n 怎么变（actor-critic 页「图示」） */
export default function ActorCriticExplorer() {
  const steps = (r: { MIN: number; MAX: number; STEP: number }) => Math.round((r.MAX - r.MIN) / r.STEP);
  return (
    <Explorable
      label="n 步回报的偏差和方差：拖动 critic 的系统偏差 Δ、噪声 σ 和步数 n，看从 s₀ 出发的 n 步回报的偏差平方、方差和均方误差"
      params={[
        { key: 'offset', label: 'critic 的系统偏差 Δ', min: 0, max: steps(AC_OFFSET), initial: Math.round(AC_OFFSET.INIT / AC_OFFSET.STEP), format: (v) => acFmt(AC_OFFSET.MIN + v * AC_OFFSET.STEP, 1) },
        { key: 'sigma', label: 'critic 的噪声 σ', min: 0, max: steps(AC_SIGMA), initial: Math.round(AC_SIGMA.INIT / AC_SIGMA.STEP), format: (v) => acFmt(AC_SIGMA.MIN + v * AC_SIGMA.STEP, 1) },
        { key: 'n', label: '步数 n', min: AC_N.MIN, max: AC_N.MAX, initial: AC_N.INIT },
      ]}
    >
      {({ offset, sigma, n }) => (
        <>
          <ActorCriticPlot offset={+(AC_OFFSET.MIN + offset * AC_OFFSET.STEP).toFixed(1)} sigma={+(AC_SIGMA.MIN + sigma * AC_SIGMA.STEP).toFixed(1)} n={n} />
          <p className="acx__note">
            {'一条 8 步的链 s₀ → s₁ → … → s₈（终点），每一步的 reward 以 1/2 的概率是 1、否则是 0，γ = 1，所以 V(sₜ) = (8 − t)/2，V(s₀) = 4。critic 在 sₜ 的估计是 V̂(sₜ) = V(sₜ) + (8 − t)/8 · (Δ + σε)：Δ 是系统偏差，ε 以 1/2 的概率取 +1 或 −1，离终点越远误差越大，终点的 V̂ 是 0。从 s₀ 出发的 n 步回报是前 n 步的 reward 加上 V̂(sₙ)，拿它估 V(s₀)；n = 1 就是 TD 目标，n = 8 是蒙特卡洛回报。均方误差是它和 V(s₀) 之差的平方的期望。读数按前 n 步 reward 之和与 ε 枚举，精确算出；纵轴的上限随 Δ 和 σ 在 2、4、8 里换。示意。'}
          </p>
        </>
      )}
    </Explorable>
  );
}
