import {
  BD,
  BD_BEST,
  BD_HORIZONS,
  BD_INIT_PARAMS,
  BD_K,
  BD_LABEL,
  BD_MEANS,
  BD_REF,
  BD_RUNS,
  BD_STRATEGIES,
  bdAuerBound,
  bdBarY,
  bdFmt,
  bdNiceMax,
  bdPath,
  bdPct,
  bdSim,
  bdX,
  bdY,
  type BdStrategy,
} from '../../lib/exploration-bandits';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  strategy: BdStrategy;
  eps: number;
  c: number;
  horizon: number;
}

/** 当前设置的名字：ε-greedy 带上 ε，UCB 带上 c */
export function bdSetting(strategy: BdStrategy, eps: number, c: number): string {
  if (strategy === 'eps') return `${BD_LABEL.eps}，ε = ${eps}`;
  if (strategy === 'ucb') return `${BD_LABEL.ucb}，c = ${c}`;
  return BD_LABEL.ts;
}

/** 三条参照：图例里的名字、读数那一行的开头 */
const REFS = [
  { key: 'eps', name: `${BD_LABEL.eps}，ε = ${BD_REF.eps}`, row: `${BD_LABEL.eps} 参照（ε = ${BD_REF.eps}）：`, sim: () => bdSim('eps', BD_REF.eps) },
  { key: 'ucb', name: `${BD_LABEL.ucb}，c = ${BD_REF.ucb}`, row: `${BD_LABEL.ucb} 参照（c = ${BD_REF.ucb}）：`, sim: () => bdSim('ucb', BD_REF.ucb) },
  { key: 'ts', name: BD_LABEL.ts, row: `${BD_LABEL.ts} 参照：`, sim: () => bdSim('ts') },
] as const;

/**
 * 左边是前 horizon 步的累计 regret（50 次运行的平均）：主色是当前设置，灰色的虚线、实线和点线是三条参照，
 * ε-greedy（ε = 0.1）、UCB（c = 1）和 Thompson sampling。右边是当前设置到第 horizon 步时平均每只手臂被拉的比例。
 * 联动 key 按策略：eps（ε-greedy 的曲线和读数 ↔ exploration_bandits.py 里随机探索的一行）、ucb（UCB 的 ↔ 算置信上界的一行）、
 * ts（Thompson sampling 的 ↔ 从后验里抽样的一行）。当前设置的曲线、横条和读数那一行跟着策略换 key。
 */
export function BanditPlot({ strategy, eps, c, horizon }: Props) {
  const cur = bdSim(strategy, strategy === 'eps' ? eps : strategy === 'ucb' ? c : 0);
  const refs = REFS.map((r) => ({ ...r, s: r.sim() }));
  const yMax = bdNiceMax(Math.max(cur.regret[horizon], ...refs.map((r) => r.s.regret[horizon])));
  const share = cur.pulls[horizon].map((n) => n / horizon);
  const setting = bdSetting(strategy, eps, c);
  return (
    <div className="bdx" data-strategy={strategy}>
      <Board width={BD.W} height={BD.H} label={`5 只手臂的伯努利老虎机，${setting}：前 ${horizon} 步的累计 regret ${bdFmt(cur.regret[horizon])}（${BD_RUNS} 次运行的平均）`}>
        <text className="bdx__title" x={BD.X0 - 30} y={12}>
          {`累计 regret（${BD_RUNS} 次运行的平均）`}
        </text>
        <text className="bdx__title" x={BD.BX - 22} y={12}>
          拉各只手臂的比例
        </text>
        {[0, yMax / 2, yMax].map((t) => (
          <g key={`y${t}`}>
            <line className="bdx__grid" x1={BD.X0} y1={bdY(t, yMax)} x2={BD.X1} y2={bdY(t, yMax)} />
            <text className="bdx__tick" x={BD.X0 - 4} y={bdY(t, yMax) + 3} textAnchor="end">
              {String(t)}
            </text>
          </g>
        ))}
        {[0, horizon / 2, horizon].map((t) => (
          <text key={`x${t}`} className="bdx__tick" x={bdX(t, horizon)} y={BD.Y0 + 12} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="bdx__tick" x={BD.X1} y={BD.Y0 + 23} textAnchor="end">
          步
        </text>
        <line className="bdx__axis" x1={BD.X0} y1={BD.Y0} x2={BD.X1} y2={BD.Y0} />
        {refs.map((r) => (
          <g key={r.key} className={`bdx__ref bdx__ref--${r.key}`} data-hl={r.key}>
            <path className="bdx__hit" d={bdPath(r.s.regret, horizon, yMax)} />
            <path className="bdx__curve" d={bdPath(r.s.regret, horizon, yMax)} />
          </g>
        ))}
        <g className="bdx__sel" data-hl={strategy}>
          <path className="bdx__hit" d={bdPath(cur.regret, horizon, yMax)} />
          <path className="bdx__curve" d={bdPath(cur.regret, horizon, yMax)} />
          <circle className="bdx__dot" cx={bdX(horizon, horizon)} cy={bdY(cur.regret[horizon], yMax)} r={3} />
        </g>
        <g className="bdx__bars" data-hl={strategy}>
          {BD_MEANS.map((m, i) => (
            <g key={m} data-arm={i}>
              <text className="bdx__tick" x={BD.BX - 4} y={bdBarY(i) + BD.BAR_H / 2 + 3} textAnchor="end">
                {`μ = ${m}`}
              </text>
              <rect className={m === BD_BEST ? 'bdx__bar bdx__bar--best' : 'bdx__bar'} x={BD.BX} y={bdBarY(i)} width={BD.BW * share[i]} height={BD.BAR_H} />
              <text className="bdx__share" x={BD.BX + BD.BW * share[i] + 3} y={bdBarY(i) + BD.BAR_H / 2 + 3}>
                {bdPct(share[i])}
              </text>
            </g>
          ))}
        </g>
        <g className="bdx__legend">
          <line className="bdx__key bdx__key--sel" x1={BD.LEGEND_X1} y1={BD.LEGEND_Y1} x2={BD.LEGEND_X1 + 14} y2={BD.LEGEND_Y1} />
          <text x={BD.LEGEND_X1 + 18} y={BD.LEGEND_Y1 + 3}>
            当前设置
          </text>
          {refs.map((r, i) => {
            const x = [BD.LEGEND_X2, BD.LEGEND_X1, BD.LEGEND_X2][i];
            const y = [BD.LEGEND_Y1, BD.LEGEND_Y2, BD.LEGEND_Y2][i];
            return (
              <g key={r.key}>
                <line className={`bdx__key bdx__key--${r.key}`} x1={x} y1={y} x2={x + 14} y2={y} />
                <text x={x + 18} y={y + 3}>
                  {r.name}
                </text>
              </g>
            );
          })}
        </g>
      </Board>
      <div className="bdx__read mono">
        <p className="bdx__row" data-hl={strategy}>
          {`当前（${setting}）前 ${horizon} 步的累计 regret：`}
          <b data-v="regret">{bdFmt(cur.regret[horizon])}</b>
        </p>
        {refs.map((r) => (
          <p key={r.key} className="bdx__row" data-hl={r.key}>
            {r.row}
            <b data-v={r.key}>{bdFmt(r.s.regret[horizon])}</b>
          </p>
        ))}
        <p>
          {`当前设置拉最好的手臂（μ = ${BD_BEST}）的比例：`}
          <b data-v="best">{bdPct(share[BD_K - 1])}</b>
        </p>
        <p>
          {`Auer 等给 UCB（c = 1）的上界：`}
          <b data-v="auer">{bdFmt(bdAuerBound(horizon))}</b>
        </p>
      </div>
    </div>
  );
}

/** 切换策略、拖动 ε、c 和步数，看 5 只伯努利手臂上 ε-greedy、UCB 和 Thompson sampling 的累计 regret（exploration-bandits 页「图示」） */
export default function BanditExplorer() {
  return (
    <Explorable
      label="多臂老虎机上的探索：切换策略，拖动 ε（只对 ε-greedy）、c（只对 UCB）和步数，看 50 次运行平均的累计 regret 和每只手臂被拉的比例"
      params={[
        { key: 'strategy', label: '策略', min: 0, max: BD_STRATEGIES.length - 1, initial: BD_INIT_PARAMS.strategy, format: (v) => BD_LABEL[BD_STRATEGIES[v]] },
        { key: 'eps', label: 'ε（只对 ε-greedy）', min: 0, max: 6, initial: BD_INIT_PARAMS.eps, format: (v) => String(v / 20) },
        { key: 'c', label: 'c（只对 UCB）', min: 0, max: 20, initial: BD_INIT_PARAMS.c, format: (v) => String(v / 10) },
        { key: 'horizon', label: '步数', min: 0, max: BD_HORIZONS.length - 1, initial: BD_INIT_PARAMS.horizon, format: (v) => String(BD_HORIZONS[v]) },
      ]}
    >
      {({ strategy, eps, c, horizon }) => (
        <>
          <BanditPlot strategy={BD_STRATEGIES[strategy]} eps={eps / 20} c={c / 10} horizon={BD_HORIZONS[horizon]} />
          <p className="bdx__note">
            5 只手臂，拉一次以概率 μ 得 1、否则得 0，μ 是 0.1、0.3、0.5、0.7、0.9。regret 是每一步比一直拉最好的手臂少拿的期望 reward（0.9 − μ）的累加。ε-greedy 的估计从 0 开始，并列时取编号小的；UCB 先把每只手臂拉一次，之后拉 μ̂ + c√(2 ln n / N) 最大的（n 是已经拉过的总次数），c = 1 就是 Auer 等的 UCB1；Thompson sampling 的先验是 Beta(1, 1)。曲线是固定种子、50 次运行的平均（第 r 次运行用种子 r），每次运行 5000 步，横轴只画到所选的步数；右边是当前设置到那一步时平均每只手臂被拉的比例。读数按这套规则精确算出。示意。
          </p>
        </>
      )}
    </Explorable>
  );
}
