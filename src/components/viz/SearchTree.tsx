import {
  BEAM_WIDTH,
  beamSearch,
  bestOfN,
  BON_SAMPLES,
  CHILDREN,
  CORRECT,
  depthOf,
  MCTS_ITER,
  mctsAfter,
  mctsIterate,
  nodeW,
  prefixScore,
  sFmt,
  ST,
  ST_H,
  stX,
} from '../../lib/search-tree';
import { arrowHead } from '../../lib/viz-layout';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

export type SearchKind = 'bon' | 'beam' | 'mcts';

interface Props {
  kind: SearchKind;
}

const ALL = Object.keys(CHILDREN).flatMap((p) => CHILDREN[p]);
const top = (node: string) => ST.ROW[depthOf(node)];

interface NodeSpec {
  /** ghost：这种方法没碰到的节点；pruned：展开了但被剪掉；on：用到最终答案的节点 */
  state: 'ghost' | 'plain' | 'pruned' | 'on' | 'new';
  label?: string;
  hl?: string;
}

/** 三种方法各自怎么画每个节点、哪些边是主色、叶子下面写什么 */
function spec(kind: SearchKind) {
  const nodes: Record<string, NodeSpec> = {};
  const marks: { node: string; text: string; hl?: string; ok?: boolean }[] = [];
  const onEdges = new Set<string>();
  let mcts: { rootN: number; uct: Record<string, number>[]; value: number; nb: number; qb: number; nb2: number; qb2: number } | null = null;
  if (kind === 'bon') {
    const best = bestOfN(BON_SAMPLES);
    const used = new Set(BON_SAMPLES.flatMap((l) => [l.slice(0, 1), l.slice(0, 2), l]));
    for (const v of ALL) nodes[v] = { state: v === best ? 'on' : used.has(v) ? 'plain' : 'ghost' };
    for (const l of BON_SAMPLES) {
      marks.push({ node: l, text: sFmt(prefixScore(l)), hl: 'score' });
      marks.push({ node: l, text: CORRECT.has(l) ? '✓' : '✗', ok: CORRECT.has(l) });
    }
    for (const v of [best.slice(0, 1), best.slice(0, 2), best]) onEdges.add(v);
  } else if (kind === 'beam') {
    const t = beamSearch(BEAM_WIDTH);
    const expanded = new Set(t.expanded.flat());
    const kept = new Set(t.kept.flat());
    for (const v of ALL) {
      if (!expanded.has(v)) nodes[v] = { state: 'ghost' };
      else nodes[v] = { state: kept.has(v) ? 'on' : 'pruned', label: sFmt(prefixScore(v)), hl: kept.has(v) ? 'keep' : undefined };
    }
    for (const l of t.expanded[t.expanded.length - 1]) marks.push({ node: l, text: CORRECT.has(l) ? '✓' : '✗', ok: CORRECT.has(l) });
    for (const v of [t.best.slice(0, 1), t.best.slice(0, 2), t.best]) onEdges.add(v);
  } else {
    const s = mctsAfter(MCTS_ITER - 1);
    const before = { n: { ...s.n }, w: { ...s.w } };
    const step = mctsIterate(s);
    for (const v of ALL) {
      const n = before.n[v] ?? 0;
      if (v === step.path[step.path.length - 1]) nodes[v] = { state: 'new', label: `估 ${sFmt(step.value)}` };
      else if (n > 0) nodes[v] = { state: step.path.includes(v) ? 'on' : 'plain', label: `${n}/${sFmt(before.w[v] / n)}` };
      else nodes[v] = { state: 'ghost' };
    }
    for (const v of step.path) onEdges.add(v);
    mcts = { rootN: before.n[''], uct: step.uct, value: step.value, nb: before.n.b, qb: before.w.b / before.n.b, nb2: s.n.b, qb2: s.w.b / s.n.b };
  }
  return { nodes, marks, onEdges, mcts };
}

const BLOCK_CLASS: Record<NodeSpec['state'], string> = {
  ghost: 'bbm__node bbm__node--ghost',
  plain: 'bbm__node',
  pruned: 'bbm__node bbm__node--pruned',
  on: 'bbm__node bbm__node--on',
  new: 'bbm__node bbm__node--new',
};

const LABEL: Record<SearchKind, string> = {
  bon: 'Best-of-N：同一棵解答树上采了 4 条完整解答，按步级分的 min 打分，选中最高的 .7 那条，答对',
  beam: `beam search：宽度 ${BEAM_WIDTH}，每一层只保留前缀分最高的 2 个，最后选中 .7 那条，答对；宽度 1 时会走到 .4 那条，答错`,
  mcts: `MCTS 的第 ${MCTS_ITER} 次迭代：按 UCT 从根选到右边，再选到没访问过的子节点，展开并用前缀分估值 .3，沿路回传`,
};

/**
 * bon-beam-mcts 页 Compare 面板（静态）：同一棵三层、每步两个候选的玩具解答树，节点里的数是前缀分（到这一步为止步级分的 min）。
 * 联动 key：score（Best-of-N 叶子下面的分、读数的一行、表格的「打分对象」一列和 best_of_n 的 return 一行）；
 * keep（beam search 保留下来的节点、读数的一行、「剪枝时机」一列和 beam_search 里排序的一行）；
 * uct（MCTS 的 UCT 分、读数的一行和 uct_score 的 return 一行）；backup（回传的箭头、读数的一行和 mcts 里回传的两行）。
 */
export default function SearchTree({ kind }: Props) {
  const { nodes, marks, onEdges, mcts } = spec(kind);
  const edges = ALL.map((v) => {
    const p = v.slice(0, -1);
    const ghost = nodes[v].state === 'ghost';
    return { v, x1: stX(p), y1: top(p) + ST.NODE_H, x2: stX(v), y2: top(v), cls: onEdges.has(v) ? 'bbm__edge bbm__edge--on' : ghost ? 'bbm__edge bbm__edge--ghost' : 'bbm__edge' };
  });
  const uctLabels = mcts ? mcts.uct.flatMap((u) => Object.entries(u).map(([node, v]) => ({ node, text: Number.isFinite(v) ? v.toFixed(2) : '∞' }))) : [];
  const mctsRead = mcts && {
    uct: `UCT：左 ${mcts.uct[0].a.toFixed(2)}、右 ${mcts.uct[0].b.toFixed(2)}，选右；右边还有一个子节点没访问过（∞），先展开它`,
    backup: `估值 ${sFmt(mcts.value)} 沿路回传：右边的 N 从 ${mcts.nb} 变成 ${mcts.nb2}，Q 从 ${sFmt(mcts.qb)} 变成 ${sFmt(mcts.qb2)}`,
  };
  // 回传的箭头：从新节点的右边往上，指回它的父节点
  const back = mcts
    ? (() => {
        const x0 = stX('b2') + ST.NODE_W / 2;
        const x = x0 + 4;
        const yB = top('b') + ST.NODE_H / 2;
        const tip = arrowHead(x, yB, stX('b') + ST.NODE_W / 2 + 2, yB, 5);
        return { d: `M ${x0} ${top('b2') + ST.NODE_H / 2} H ${x} V ${yB} H ${tip.base.x}`, tip: tip.points };
      })()
    : null;
  return (
    <div className="bbm" data-bbm={kind}>
      <Board width={ST.W} height={ST_H} label={LABEL[kind]} framed={false}>
        {edges.map((e) => (
          <line key={e.v} className={e.cls} x1={e.x1} y1={e.y1} x2={e.x2} y2={e.y2} />
        ))}
        <Block x={stX('') - 16} y={top('')} w={32} h={ST.NODE_H} label={mcts ? `N=${mcts.rootN}` : '题目'} className="bbm__root" />
        {ALL.map((v) => {
          const n = nodes[v];
          const w = nodeW(v);
          return (
            <Block
              key={v}
              x={stX(v) - w / 2}
              y={top(v)}
              w={w}
              h={ST.NODE_H}
              tone={n.state === 'on' ? 'accent' : 'muted'}
              hl={n.hl}
              dashed={n.state === 'pruned' || n.state === 'new'}
              label={n.label}
              className={BLOCK_CLASS[n.state]}
            />
          );
        })}
        {marks.map((m, i) => (
          <text
            key={i}
            className={m.hl ? 'bbm__mark bbm__mark--score' : m.ok ? 'bbm__mark bbm__mark--ok' : 'bbm__mark'}
            data-hl={m.hl}
            x={stX(m.node)}
            y={m.hl ? ST.MARK_Y : ST.MARK_Y + 12}
            textAnchor="middle"
          >
            {m.text}
          </text>
        ))}
        {uctLabels.map((u) => (
          <text key={u.node} className="bbm__uct" data-hl="uct" x={stX(u.node)} y={top(u.node) - 4} textAnchor="middle">
            {u.text}
          </text>
        ))}
        {back && (
          <g className="bbm__back" data-hl="backup">
            <path className="bbm__backhit" d={back.d} />
            <path className="bbm__backline" d={back.d} />
            <polygon className="bbm__backhead" points={back.tip} />
          </g>
        )}
      </Board>
      <div className="bbm__read mono">
        {kind === 'bon' && (
          <>
            <p className="bbm__row" data-hl="score">
              {`${BON_SAMPLES.length} 条完整解答的分（步级分取 min）：${BON_SAMPLES.map((l) => sFmt(prefixScore(l))).join('、')}`}
            </p>
            <p>{`选中 ${sFmt(prefixScore(bestOfN(BON_SAMPLES)))} 那条：${CORRECT.has(bestOfN(BON_SAMPLES)) ? '答对' : '答错'}`}</p>
          </>
        )}
        {kind === 'beam' && (
          <>
            <p className="bbm__row" data-hl="keep">
              {`宽度 ${BEAM_WIDTH}：每层留前缀分最高的 ${BEAM_WIDTH} 个，最后选中 ${sFmt(prefixScore(beamSearch(BEAM_WIDTH).best))} 那条，答对`}
            </p>
            <p>{`宽度 1（贪心）：${beamSearch(1).kept.map((k) => sFmt(prefixScore(k[0]))).join(' → ')}，答错`}</p>
          </>
        )}
        {mctsRead && (
          <>
            <p className="bbm__row" data-hl="uct">
              {mctsRead.uct}
            </p>
            <p className="bbm__row" data-hl="backup">
              {mctsRead.backup}
            </p>
          </>
        )}
      </div>
    </div>
  );
}
