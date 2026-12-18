import type { ReactNode } from 'react';
import {
  MB,
  MB_ARROWS,
  MB_DEPTH,
  MB_GOAL,
  MB_GRID_K,
  MB_LEAF,
  MB_VSTAR,
  mbBestPath,
  mbCell,
  mbCellX,
  mbCellY,
  mbFmt,
  mbGreedy,
  mbHistory,
  mbIndex,
  mbLevel,
  mbNodeX,
  mbReadout,
  mbSolve,
  mbStar,
  mbSub,
  mbSup,
  mbTerminal,
  mbUniform,
} from '../../lib/mdp-bellman';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 7 步：网格上的 V₀、V₁、V₂、V₅、V* 和贪心策略，再换成 LLM 的确定树、在树上倒推 */
export const MB_STEP_DEFS: StepDef[] = [
  {
    title: '① 网格世界：状态、动作、转移和 reward',
    caption:
      '16 个格子是状态。右上角的终点（走进去 +1）和它下面的陷阱（走进去 −1）是终止状态，价值记成 0；走进别的格子都是 −0.04，撞墙留在原地也算一步。每格有上、下、左、右 4 个动作，右边的小图是转移：0.8 的概率走向想去的方向，0.1、0.1 滑向两侧。γ = 0.9。值迭代从 V₀ = 0 开始，格子里写的是当前的 V，下面横条的长短是 |V|（主色是正，警示色是负）。',
  },
  {
    title: '② V₁：只看一步',
    caption:
      'V₁(s) = max_a [r(s, a) + γ Σ P(s′|s, a) V₀(s′)]，V₀ 全是 0，所以 V₁ 就是走一步的期望 reward r(s, a) 里最大的那个。终点左边那格选「右」：0.8 × 1 + 0.1 × (−0.04) + 0.1 × (−0.04) = 0.792。其余的格子最好也只能拿到 −0.04（陷阱旁边的格子选一个滑不进陷阱的方向）。Bellman 残差 ‖V₁ − V₀‖∞ 就是 0.792。',
  },
  {
    title: '③ V₂：价值往外传一格',
    caption:
      'V₂ 拿 V₁ 再备份一次：终点左边那格的价值传到了它的两个邻居（0.52、0.43），别的格子是两步的 −0.04 − 0.9 × 0.04 = −0.076。每一轮所有格子都用上一轮的 V 同时更新；边算边用新值（in-place）也收敛，但中间的 Vₖ 不是这些数。',
  },
  {
    title: '④ V₅：误差的上界每轮乘上 γ',
    caption:
      '五轮以后，离终点 5 步以内的格子都有了正的价值，左下角离终点 6 步，还是负的。Bellman 最优备份在 ‖·‖∞ 下是 γ-压缩，V* 是它的不动点，所以离 V* 的误差每轮至少乘上 γ：‖Vₖ − V*‖∞ ≤ γᵏ‖V₀ − V*‖∞，读数里两边都写出来了。对 V₅ 贪心得到的策略已经和最优策略一样，误差却还有 0.461：策略比价值先收敛。',
  },
  {
    title: '⑤ V* 和贪心策略',
    caption:
      '一直迭代到残差小于 10⁻⁶（第 24 轮），得到 V*。对 V* 贪心，每格取 r(s, a) + γ Σ P(s′|s, a) V*(s′) 最大的动作（箭头），就是最优策略：最上面一行往右，其余大多往上；陷阱正下面那格往左绕开陷阱，因为往上有 0.8 的概率走进去；再下面那格也往左，因为往上只到那一格（价值 0.20），往左的格子价值更高（0.33）。',
  },
  {
    title: '⑥ LLM 的 MDP：状态是前缀，转移是确定的',
    caption:
      '换成生成回答：状态是题目加上已经写出的 token，动作是下一个 token，转移是确定的，就是把 token 接在后面，所以状态连成一棵树。这里词表只有 a、b，回答长 3 个 token，8 个叶子是 8 条回答；reward 只在写完时给（结果奖励，数是编的），中间每一步都是 0，γ = 1。',
  },
  {
    title: '⑦ 树上倒推：从叶子往根取最大',
    caption:
      '视野有限、转移确定时，从最后一层往回算一遍就解出 Bellman 最优方程：V*(前缀) = max(V*(前缀 a), V*(前缀 b))。主色的路径是最优回答 abb，V*(根) = 0.9，就是 8 条回答里最大的 reward。均匀乱写的策略，V^π 是子节点的平均：先写 b 的 0.475 比先写 a 的 0.45 高，可最优的第一个 token 是 a，评估一个策略和求最优策略不是一回事。真实的词表有十几万个 token、回答有几千个 token，这棵树没法展开。',
  },
];

/** 网格的第 step 步画哪一轮的 V（第 ⑤ 步是 V*） */
const gridV = (step: number): number[] => (step < MB_GRID_K.length ? mbHistory(MB_GRID_K[step])[MB_GRID_K[step]] : MB_VSTAR);

/** 对 V_k 贪心的策略和最优策略有几格不同（只在 k = 5 时用：V₁、V₂ 的 Q 有并列，并列怎么取会改变答案） */
export function mbPolicyDiff(k: number): number {
  const best = mbGreedy(MB_VSTAR);
  return mbGreedy(mbHistory(k)[k]).filter((a, s) => a !== best[s]).length;
}

/** 贪心策略里每个方向各有几格 */
export function mbPolicyCounts(): number[] {
  const pi = mbGreedy(MB_VSTAR);
  return MB_ARROWS.map((_, a) => pi.filter((x) => x === a).length);
}

function Grid({ step }: { step: number }) {
  const V = gridV(step);
  const pi = step === 4 ? mbGreedy(MB_VSTAR) : null;
  const bar = MB.CELL - 10;
  return (
    <>
      <g className="mdb__vals" data-hl={step === 0 ? undefined : 'vi'}>
        {V.map((v, s) => {
          const x = mbCellX(s);
          const y = mbCellY(s);
          if (mbTerminal(s))
            return (
              <g key={s} className={s === MB_GOAL ? 'mdb__cell mdb__cell--goal' : 'mdb__cell mdb__cell--trap'} data-s={s}>
                <rect x={x + 1} y={y + 1} width={MB.CELL - 2} height={MB.CELL - 2} rx={3} />
                <text className="mdb__tag" x={x + MB.CELL / 2} y={y + 18} textAnchor="middle">
                  {s === MB_GOAL ? '终点' : '陷阱'}
                </text>
                <text className="mdb__tag" x={x + MB.CELL / 2} y={y + 31} textAnchor="middle">
                  {s === MB_GOAL ? '+1' : '−1'}
                </text>
              </g>
            );
          return (
            <g key={s} className="mdb__cell" data-s={s}>
              <rect x={x + 1} y={y + 1} width={MB.CELL - 2} height={MB.CELL - 2} rx={3} />
              <text className="mdb__v" x={x + MB.CELL / 2} y={y + (pi ? 29 : 24)} textAnchor="middle">
                {mbCell(v)}
              </text>
              <rect className={v < 0 ? 'mdb__bar mdb__bar--neg' : 'mdb__bar'} x={x + 5} y={y + MB.CELL - 9} width={Math.round(Math.min(1, Math.abs(v)) * bar * 100) / 100} height={3} />
            </g>
          );
        })}
      </g>
      {pi && (
        <g className="mdb__policy" data-hl="greedy">
          {pi.map((a, s) =>
            a < 0 ? null : (
              <text key={s} className="mdb__arrow" data-a={a} x={mbCellX(s) + MB.CELL / 2} y={mbCellY(s) + 15} textAnchor="middle">
                {MB_ARROWS[a]}
              </text>
            ),
          )}
        </g>
      )}
      <Legend />
    </>
  );
}

/** 右边的小图：选「右」时往哪走，以及 reward 和 γ */
function Legend() {
  const cx = MB.LEG_X + 40;
  const cy = 52;
  return (
    <g className="mdb__legend">
      <text className="mdb__leg" x={MB.LEG_X} y={20}>
        转移（选「右」）：
      </text>
      <rect className="mdb__legcell" x={cx - 10} y={cy - 10} width={20} height={20} rx={2} />
      <line className="mdb__legarrow" x1={cx + 10} y1={cy} x2={cx + 30} y2={cy} />
      <line className="mdb__legarrow mdb__legarrow--slip" x1={cx} y1={cy - 10} x2={cx} y2={cy - 22} />
      <line className="mdb__legarrow mdb__legarrow--slip" x1={cx} y1={cy + 10} x2={cx} y2={cy + 22} />
      <text className="mdb__leg" x={cx + 32} y={cy + 3}>
        0.8
      </text>
      <text className="mdb__leg" x={cx + 4} y={cy - 18}>
        0.1
      </text>
      <text className="mdb__leg" x={cx + 4} y={cy + 25}>
        0.1
      </text>
      <text className="mdb__leg" x={MB.LEG_X} y={104}>
        走进终点 +1
      </text>
      <text className="mdb__leg" x={MB.LEG_X} y={118}>
        走进陷阱 −1
      </text>
      <text className="mdb__leg" x={MB.LEG_X} y={132}>
        其余每步 −0.04
      </text>
      <text className="mdb__leg" x={MB.LEG_X} y={146}>
        γ = 0.9
      </text>
    </g>
  );
}

function Tree({ solved }: { solved: boolean }) {
  const best = mbBestPath();
  const onPath = (p: string) => solved && best.startsWith(p);
  const nodes: ReactNode[] = [];
  const edges: ReactNode[] = [];
  for (let d = 0; d <= MB_DEPTH; d++) {
    for (const p of mbLevel(d)) {
      const x = mbNodeX(p);
      const y = MB.TREE_Y[d];
      if (d > 0) {
        const parent = p.slice(0, -1);
        const px = mbNodeX(parent);
        const py = MB.TREE_Y[d - 1] + MB.NODE_H;
        edges.push(
          <g key={`e${p}`} className={onPath(p) ? 'mdb__edge mdb__edge--best' : 'mdb__edge'}>
            <line x1={px} y1={py} x2={x} y2={y} />
            <text className="mdb__tok" x={(px + x) / 2 + (p.endsWith('a') ? -6 : 6)} y={(py + y) / 2 + 3} textAnchor="middle">
              {p.slice(-1)}
            </text>
          </g>,
        );
      }
      const leaf = d === MB_DEPTH;
      const label = leaf ? String(MB_LEAF[mbIndex(p)]) : solved ? mbStar(p).toFixed(2) : d === 0 ? '题目' : '';
      nodes.push(
        <g key={`n${p}`} className={`mdb__node${leaf ? ' mdb__node--leaf' : ''}${onPath(p) ? ' mdb__node--best' : ''}`} data-p={p} data-hl={leaf ? 'leaf' : solved ? 'backup' : undefined}>
          <rect x={x - MB.NODE_W / 2} y={y} width={MB.NODE_W} height={MB.NODE_H} rx={3} />
          <text x={x} y={y + 10.5} textAnchor="middle">
            {label}
          </text>
          {leaf && (
            <text className="mdb__seq" x={x} y={y + MB.NODE_H + 11} textAnchor="middle">
              {p}
            </text>
          )}
        </g>,
      );
    }
  }
  return (
    <>
      {edges}
      {nodes}
    </>
  );
}

function Readouts({ step }: { step: number }) {
  if (step === 0)
    return (
      <p className="mdb__row">
        {'V₀ = 0，离 V* 的误差 ‖V₀ − V*‖∞ = '}
        <b data-v="err0">{mbFmt(mbReadout(0).error)}</b>
      </p>
    );
  if (step < MB_GRID_K.length) {
    const r = mbReadout(MB_GRID_K[step]);
    const k = mbSub(r.k);
    return (
      <>
        <p className="mdb__row" data-hl="res">
          {`Bellman 残差 ‖V${k} − V${mbSub(r.k - 1)}‖∞ = `}
          <b data-v="res">{mbFmt(r.residual!)}</b>
        </p>
        <p className="mdb__row">
          {`离 V* 的误差 ‖V${k} − V*‖∞ = `}
          <b data-v="err">{mbFmt(r.error)}</b>
          {` ≤ γ${mbSup(r.k)}‖V₀ − V*‖∞ = `}
          <b data-v="bound">{mbFmt(r.bound)}</b>
        </p>
        {r.k === 5 && (
          <p className="mdb__row" data-hl="greedy">
            {'对 V₅ 贪心：和最优策略有 '}
            <b data-v="diff">{String(mbPolicyDiff(5))}</b>
            {' 格不同'}
          </p>
        )}
      </>
    );
  }
  if (step === 4) {
    const [up, , left, right] = mbPolicyCounts();
    return (
      <>
        <p className="mdb__row" data-hl="res">
          {'残差第一次小于 10⁻⁶：第 '}
          <b data-v="iters">{String(mbSolve(1e-6).iters)}</b>
          {' 轮'}
        </p>
        <p className="mdb__row" data-hl="greedy">
          {'对 V* 贪心：'}
          <b data-v="up">{String(up)}</b>
          {' 格往上，'}
          <b data-v="right">{String(right)}</b>
          {' 格往右，'}
          <b data-v="left">{String(left)}</b>
          {' 格往左'}
        </p>
      </>
    );
  }
  if (step === 5) {
    const i = MB_LEAF.reduce((b, v, j) => (v > MB_LEAF[b] ? j : b), 0);
    return (
      <p className="mdb__row" data-hl="leaf">
        {'8 条回答里 reward 最大的：'}
        <b data-v="argmax">{mbLevel(MB_DEPTH)[i]}</b>
        {'，'}
        <b data-v="max">{mbFmt(MB_LEAF[i])}</b>
      </p>
    );
  }
  return (
    <>
      <p className="mdb__row" data-hl="backup">
        {'倒推：V*(根) = '}
        <b data-v="root">{mbFmt(mbStar(''))}</b>
        {'，最优回答 '}
        <b data-v="path">{mbBestPath()}</b>
      </p>
      <p className="mdb__row">
        {'均匀策略：V^π(a) = '}
        <b data-v="pia">{mbFmt(mbUniform('a'))}</b>
        {'，V^π(b) = '}
        <b data-v="pib">{mbFmt(mbUniform('b'))}</b>
      </p>
    </>
  );
}

/**
 * 第 step 步：第 ①–⑤ 步是 4×4 的网格（格子里是 V，下面横条的长短是 |V|，第 ⑤ 步加贪心的箭头，右边是转移和 reward 的说明），
 * 第 ⑥、⑦ 步是词表 {a, b}、长度 3 的树（叶子是 reward，第 ⑦ 步每个节点写 V*，主色的是最优回答）。
 * 联动 key：vi（格子里的 V ↔ value_iteration 里备份的一行）、res（残差那一行读数 ↔ 算残差的一行）、greedy（箭头和策略那一行读数 ↔ 取 argmax 的一行）、
 * leaf（叶子 ↔ backward_induction 里返回 reward 的一行）、backup（第 ⑦ 步的内部节点和根的读数 ↔ 取最大的一行）。
 */
export function MdpBellmanFigure({ step }: { step: number }) {
  const grid = step <= 4;
  return (
    <div className="mdb" data-step={step}>
      <Board width={MB.W} height={MB.H} label={`MDP 和 Bellman 方程第 ${step + 1} 步：${MB_STEP_DEFS[step].title}`}>
        {grid ? <Grid step={step} /> : <Tree solved={step === 6} />}
      </Board>
      <div className="mdb__read mono">
        <Readouts step={step} />
      </div>
    </div>
  );
}

/** mdp-bellman 页「图示」：网格世界上的值迭代，再到 LLM 的确定树上倒推，七步 */
export default function MdpBellmanStepper() {
  return (
    <Stepper label="MDP 和 Bellman 方程：4×4 网格世界上的值迭代 V₁、V₂、V₅ 到 V* 和贪心策略，再在词表 2、长度 3 的 LLM 确定树上倒推" steps={MB_STEP_DEFS}>
      {(step) => <MdpBellmanFigure step={step} />}
    </Stepper>
  );
}
