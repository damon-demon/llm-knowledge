import {
  MT_GROUP,
  MT_KINDS,
  MT_KIND_LABEL,
  MT_LAM,
  MT_M,
  MT_T,
  MT_W,
  MTX,
  mtCells,
  mtCost,
  mtCX,
  mtFill,
  mtFmt,
  mtFmt3,
  mtLam,
  mtMse,
  mtPlay,
  mtRY,
  mtSigns,
  mtTrueAdv,
  mtW,
  type MtKind,
} from '../../lib/multi-turn-credit';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  kind: MtKind;
  lam: number;
  w: number;
  m: number;
}

const ACT = (a: string) => (a === 'g' ? '好' : '差');

/**
 * multi-turn-credit 页的热力图：一组 8 条轨迹（8 种走法各一条），每格是这一条在这一轮拿到的优势；列头是轮次 t = 0、1、2（和 rl-env-interface 的记号一样从 0 数）。
 * 格子里上面是这一轮开始时找到的篇数 h 和这一轮的查询，下面是优势；正的填主色、负的填警示色，填充的不透明度跟着绝对值（mtFill）；
 * 真实优势是 0 的格子（这一轮怎么选都不影响结果）是灰色的虚线框。右边一列是回报 R。
 * 联动 key：当前做法的 key（traj、gigpo、gae、branch）挂在 24 个格子和读数上 ↔ multi_turn_credit.py 里那种估计的一行。
 */
export function CreditPlot({ kind, lam, w, m }: Props) {
  const cells = mtCells(kind, { lam, w, m });
  const signs = mtSigns(cells);
  const mse = mtMse(kind, { lam, w, m });
  return (
    <div className="mtc" data-kind={kind} data-lam={lam} data-w={w} data-m={m}>
      <Board width={MTX.W} height={MTX.H} label={`${MT_KIND_LABEL[kind]}：一组 8 条轨迹每一轮的优势，符号对的格子 ${signs.ok} / ${signs.n}，精确平均的均方误差 ${mtFmt3(mse)}`}>
        <text className="mtc__head" x={MTX.LX} y={16} textAnchor="end">
          走法
        </text>
        {Array.from({ length: MT_T }, (_, t) => (
          <text key={t} className="mtc__head" x={mtCX(t) + MTX.CW / 2} y={16} textAnchor="middle">
            {`t = ${t}`}
          </text>
        ))}
        <text className="mtc__head" x={MTX.RX} y={16} textAnchor="middle">
          R
        </text>
        {MT_GROUP.map((a, i) => {
          const p = mtPlay(a);
          const y = mtRY(i);
          return (
            <g key={a} className="mtc__traj" data-traj={a}>
              <text className="mtc__lab" x={MTX.LX} y={y + 16} textAnchor="end">
                {[...a].map(ACT).join('')}
              </text>
              {p.states.map((s, t) => {
                const v = cells[i][t];
                const flat = Math.abs(mtTrueAdv(s, a[t])) < 1e-12;
                const sign = Math.abs(v) < 1e-12 ? 'zero' : v > 0 ? 'pos' : 'neg';
                const x = mtCX(t);
                return (
                  <g key={t} className={`mtc__cell mtc__cell--${sign}${flat ? ' mtc__cell--flat' : ''}`} data-t={t} data-a={mtFmt(v)}>
                    <rect x={x} y={y} width={MTX.CW} height={MTX.CH} rx={3} fillOpacity={sign === 'zero' ? undefined : mtFill(v)} data-hl={kind} />
                    <text className="mtc__st" x={x + MTX.CW / 2} y={y + 10} textAnchor="middle">
                      {`h=${s[1]} · ${ACT(a[t])}`}
                    </text>
                    <text className="mtc__v" x={x + MTX.CW / 2} y={y + 21} textAnchor="middle">
                      {mtFmt(v)}
                    </text>
                  </g>
                );
              })}
              <text className="mtc__r" x={MTX.RX} y={y + 16} textAnchor="middle">
                {String(p.rewards[MT_T - 1])}
              </text>
            </g>
          );
        })}
      </Board>
      <div className="mtc__read">
        <p className="mtc__row" data-hl={kind}>
          {'这一组里符号对的格子：'}
          <b data-v="sign">{`${signs.ok} / ${signs.n}`}</b>
          {`（不算真实优势是 0 的 ${signs.flat} 格）`}
        </p>
        <p className="mtc__row" data-hl={kind}>
          {`真实优势是 0 的 ${signs.flat} 格里，拿到非 0 优势的：`}
          <b data-v="flat">{`${signs.flatNonZero} / ${signs.flat}`}</b>
        </p>
        <p className="mtc__row" data-hl={kind}>
          {'和真实优势的均方误差（精确平均）：'}
          <b data-v="mse">{mtFmt3(mse)}</b>
        </p>
        <p className="mtc__row">
          {'代价：'}
          <b data-v="cost">{mtCost(kind, m)}</b>
        </p>
      </div>
    </div>
  );
}

const NOTE: Record<MtKind, string> = {
  traj: '轨迹级：组里 8 条的回报减去组内平均，每一轮都用这一个数（GRPO 不除标准差的做法）。均方误差在所有可能的组上平均：组里另外 7 条各自独立地按策略采。',
  gigpo: '锚状态：所有轨迹里环境状态 (t, h) 相同的步放进一组，回报减去组内平均（GiGPO 的步级优势，本页 γ = 1）。这一组正好是 8 种走法各一条，组内平均就是真的价值 V，所以这一组的数和 critic 准确、λ = 1 时的轮级 GAE 一样；均方误差在所有可能的组上平均。',
  gae: '轮级 GAE：一轮是一步，γ = 1。critic 给的 V 是真的 V 和起点的价值 1/2 按 w 混合（w = 0 时准确，w = 1 时对每个状态都给 1/2）。环境是确定的，critic 准确时 λ = 0 就得到真实优势；均方误差在 8 种走法上平均。',
  branch: '分叉比较：从这一轮开始时的状态再按策略跑 m 条兄弟分支，自己的回报减去它们的平均回报。图里的兄弟分支用固定的伪随机数采，均方误差在所有可能的兄弟分支上精确平均。',
};

export default function CreditExplorer() {
  return (
    <Explorable
      label="三轮搜索任务的一组 8 条轨迹：切换四种优势估计，拖动 λ、critic 的误差 w 和兄弟分支数 m，看每一轮的优势、符号对的格子和均方误差"
      params={[
        { key: 'kind', label: '做法', min: 0, max: MT_KINDS.length - 1, initial: 0, format: (v) => MT_KIND_LABEL[MT_KINDS[v]] },
        { key: 'lam', label: 'λ（GAE）', min: 0, max: Math.round((MT_LAM.MAX - MT_LAM.MIN) / MT_LAM.STEP), initial: Math.round((MT_LAM.INIT - MT_LAM.MIN) / MT_LAM.STEP), format: (v) => String(mtLam(v)) },
        { key: 'w', label: 'critic 的误差 w（GAE）', min: 0, max: Math.round((MT_W.MAX - MT_W.MIN) / MT_W.STEP), initial: Math.round((MT_W.INIT - MT_W.MIN) / MT_W.STEP), format: (v) => String(mtW(v)) },
        { key: 'm', label: '兄弟分支数 m（分叉）', min: MT_M.MIN, max: MT_M.MAX, initial: MT_M.INIT, format: (v) => String(v) },
      ]}
    >
      {({ kind, lam, w, m }) => (
        <>
          <CreditPlot kind={MT_KINDS[kind]} lam={mtLam(lam)} w={mtW(w)} m={m} />
          <p className="mtc__note">{`${NOTE[MT_KINDS[kind]]}三轮各发一个查询，好查询找到一篇有用的文档、差查询什么也找不到，找到两篇或更多才答得对（R = 1）；策略每轮各以 1/2 选好、差，h 是这一轮开始时已经找到的篇数。示意。`}</p>
        </>
      )}
    </Explorable>
  );
}
