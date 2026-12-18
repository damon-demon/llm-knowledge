import {
  RW,
  RW_EPISODES,
  RW_ETAS,
  RW_INIT_PARAMS,
  RW_METHOD_LABEL,
  RW_METHODS,
  RW_REF,
  RW_STATES,
  RW_TRUE,
  rwCurvePath,
  rwEpisodeX,
  rwFmt,
  rwFmt2,
  rwRmsY,
  rwRun,
  rwStateX,
  rwValueY,
  rwValuesPath,
  type RwMethod,
} from '../../lib/td-q-learning';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const V_TICKS = [0, 0.5, 1];
const RMS_TICKS = [0, 0.1, 0.2];
const N_TICKS = [0, 50, 100];

interface Props {
  method: RwMethod;
  eta: number;
  lam: number;
  n: number;
}

/** 当前设置的名字：TD(λ) 带上 λ */
export function rwSetting(method: RwMethod, eta: number, lam: number): string {
  return method === 'trace' ? `${RW_METHOD_LABEL[method]}，η = ${eta}，λ = ${lam}` : `${RW_METHOD_LABEL[method]}，η = ${eta}`;
}

/**
 * 左边是第 1 次运行在第 n 回合后的 V(A) 到 V(E)（主色的点），虚线是真值；右边是 RMS 误差随回合的曲线（100 次运行的平均），
 * 主色是当前设置，灰色的虚线和实线是两条参照：蒙特卡洛（η = 0.02）和 TD(0)（η = 0.1）。竖线标出第 n 回合。
 * 联动 key 按做法：mc（蒙特卡洛的曲线和读数 ↔ td_q_learning.py 里蒙特卡洛更新的一行）、td（TD(0) 的 ↔ TD(0) 更新的一行）、
 * trace（TD(λ) 的 ↔ 资格迹更新的一行）。当前设置的曲线和读数那一行跟着做法换 key。
 */
export function RandomWalkPlot({ method, eta, lam, n }: Props) {
  const run = rwRun(method, eta, lam);
  const mc = rwRun('mc', RW_REF.mc);
  const td = rwRun('td', RW_REF.td);
  const est = run.first[n];
  const x = rwEpisodeX(n);
  return (
    <div className="rwx" data-method={method}>
      <Board width={RW.W} height={RW.H} label={`随机游走，${rwSetting(method, eta, lam)}：第 ${n} 回合后 RMS 误差 ${rwFmt(run.curve[n])}（100 次运行的平均）`}>
        <text className="rwx__title" x={RW.LX0 - 24} y={12}>
          第 1 次运行的估计
        </text>
        <text className="rwx__title" x={RW.RX0 - 22} y={12}>
          RMS 误差（100 次运行的平均）
        </text>
        {V_TICKS.map((t) => (
          <g key={`v${t}`}>
            <line className="rwx__grid" x1={RW.LX0 - 6} y1={rwValueY(t)} x2={RW.LX1 + 6} y2={rwValueY(t)} />
            <text className="rwx__tick" x={RW.LX0 - 9} y={rwValueY(t) + 3} textAnchor="end">
              {String(t)}
            </text>
          </g>
        ))}
        {RW_STATES.map((s, i) => (
          <text key={s} className="rwx__tick" x={rwStateX(i)} y={RW.Y0 + 12} textAnchor="middle">
            {s}
          </text>
        ))}
        <path className="rwx__true" d={rwValuesPath(RW_TRUE)} />
        <g className="rwx__est" data-hl={method}>
          <path className="rwx__line" d={rwValuesPath(est)} />
          {est.map((v, i) => (
            <circle key={i} className="rwx__dot" data-s={RW_STATES[i]} cx={rwStateX(i)} cy={rwValueY(v)} r={3} />
          ))}
        </g>
        {RMS_TICKS.map((t) => (
          <g key={`e${t}`}>
            <line className="rwx__grid" x1={RW.RX0} y1={rwRmsY(t)} x2={RW.RX1} y2={rwRmsY(t)} />
            <text className="rwx__tick" x={RW.RX0 - 4} y={rwRmsY(t) + 3} textAnchor="end">
              {t.toFixed(1)}
            </text>
          </g>
        ))}
        {N_TICKS.map((t) => (
          <text key={`n${t}`} className="rwx__tick" x={rwEpisodeX(t)} y={RW.Y0 + 12} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="rwx__tick" x={RW.RX1} y={RW.Y0 + 23} textAnchor="end">
          回合
        </text>
        <line className="rwx__axis" x1={RW.RX0} y1={RW.Y0} x2={RW.RX1} y2={RW.Y0} />
        <line className="rwx__now" x1={x} y1={RW.Y0} x2={x} y2={RW.Y1} />
        <g className="rwx__ref rwx__ref--mc" data-hl="mc">
          <path className="rwx__hit" d={rwCurvePath(mc.curve)} />
          <path className="rwx__curve" d={rwCurvePath(mc.curve)} />
        </g>
        <g className="rwx__ref rwx__ref--td" data-hl="td">
          <path className="rwx__hit" d={rwCurvePath(td.curve)} />
          <path className="rwx__curve" d={rwCurvePath(td.curve)} />
        </g>
        <g className="rwx__sel" data-hl={method}>
          <path className="rwx__hit" d={rwCurvePath(run.curve)} />
          <path className="rwx__curve" d={rwCurvePath(run.curve)} />
          <circle className="rwx__dot" cx={x} cy={rwRmsY(run.curve[n])} r={3} />
        </g>
        <g className="rwx__legend">
          <line className="rwx__key rwx__key--sel" x1={RW.LX0 - 24} y1={RW.LEGEND_Y} x2={RW.LX0 - 10} y2={RW.LEGEND_Y} />
          <text x={RW.LX0 - 6} y={RW.LEGEND_Y + 3}>
            当前设置
          </text>
          <line className="rwx__key rwx__key--mc" x1={RW.LX0 + 38} y1={RW.LEGEND_Y} x2={RW.LX0 + 52} y2={RW.LEGEND_Y} />
          <text x={RW.LX0 + 56} y={RW.LEGEND_Y + 3}>
            蒙特卡洛，η = 0.02
          </text>
          <line className="rwx__key rwx__key--td" x1={RW.LX0 + 152} y1={RW.LEGEND_Y} x2={RW.LX0 + 166} y2={RW.LEGEND_Y} />
          <text x={RW.LX0 + 170} y={RW.LEGEND_Y + 3}>
            TD(0)，η = 0.1
          </text>
        </g>
      </Board>
      <div className="rwx__read mono">
        <p className="rwx__row" data-hl={method}>
          {`当前（${rwSetting(method, eta, lam)}）第 ${n} 回合后的 RMS 误差：`}
          <b data-v="rms">{rwFmt(run.curve[n])}</b>
        </p>
        <p className="rwx__row" data-hl="mc">
          {'蒙特卡洛参照（η = 0.02）：'}
          <b data-v="mc">{rwFmt(mc.curve[n])}</b>
        </p>
        <p className="rwx__row" data-hl="td">
          {'TD(0) 参照（η = 0.1）：'}
          <b data-v="td">{rwFmt(td.curve[n])}</b>
        </p>
        <p>
          {'第 1 次运行的 V(A) 到 V(E)：'}
          <b data-v="est">{est.map(rwFmt2).join(' ')}</b>
          {'（真值 '}
          {RW_TRUE.map(rwFmt2).join(' ')}
          {'）'}
        </p>
      </div>
    </div>
  );
}

/** 切换做法、拖动步长 η、λ 和回合数，看随机游走上蒙特卡洛、TD(0)、TD(λ) 的误差曲线（td-q-learning 页「图示」） */
export default function RandomWalkExplorer() {
  return (
    <Explorable
      label="随机游走上的蒙特卡洛和 TD：切换做法，拖动步长 η、λ（只对 TD(λ) 起作用）和回合数，看 100 次运行平均的 RMS 误差和第 1 次运行的估计"
      params={[
        { key: 'method', label: '做法', min: 0, max: RW_METHODS.length - 1, initial: RW_INIT_PARAMS.method, format: (v) => RW_METHOD_LABEL[RW_METHODS[v]] },
        { key: 'eta', label: '步长 η', min: 0, max: RW_ETAS.length - 1, initial: RW_INIT_PARAMS.eta, format: (v) => String(RW_ETAS[v]) },
        { key: 'lam', label: 'λ（只对 TD(λ)）', min: 0, max: 10, initial: RW_INIT_PARAMS.lam, format: (v) => (v / 10).toFixed(1) },
        { key: 'n', label: '回合', min: 0, max: RW_EPISODES, initial: RW_INIT_PARAMS.n },
      ]}
    >
      {({ method, eta, lam, n }) => (
        <>
          <RandomWalkPlot method={RW_METHODS[method]} eta={RW_ETAS[eta]} lam={lam / 10} n={n} />
          <p className="rwx__note">
            5 个状态 A 到 E 排成一行，从 C 出发，每步各以 1/2 的概率往左或往右；从 E 往右出去 reward 1，从 A 往左出去 0，γ = 1，真值是 1/6 到 5/6（Sutton & Barto 第 2 版例 6.2）。估计都从 0.5 开始。蒙特卡洛用常数步长、每次访问都更新，回合结束后一起更新；TD(0) 和 TD(λ)（累积的资格迹）每走一步就更新。右边的曲线是固定种子、100 次运行的平均（第 r 次运行用种子 r），每次运行 100 个回合，超过 0.25 的部分画在顶上；左边是第 1 次运行，小于 0 的估计画在底边，大于 1 的画在顶上。读数按这套规则精确算出。示意。
          </p>
        </>
      )}
    </Explorable>
  );
}
