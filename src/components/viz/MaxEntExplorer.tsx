import { ME_BETAS, ME_INIT, ME_LEAF, ME_NAMES, ME_R, ME_REF, ME_SEQS, MEX, meFmt, meOne, meTree } from '../../lib/maxent-rl';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  beta: number;
  tree: boolean;
}

const REF_ER = ME_R.reduce((s, x, a) => s + x * ME_REF[a], 0);
const REF_H = ME_REF.reduce((s, p) => s - p * Math.log(p), 0);
const HARD = { s0: Math.max(ME_LEAF.aa, ME_LEAF.ab, ME_LEAF.ba, ME_LEAF.bb), a: Math.max(ME_LEAF.aa, ME_LEAF.ab), b: Math.max(ME_LEAF.ba, ME_LEAF.bb) };

/** 一步：5 组柱，空心的是 π_ref，主色实心的是 π*，柱上写 π* 的值，柱下写回答和 reward */
function OneStep({ beta }: { beta: number }) {
  const one = meOne(beta);
  const bh = (p: number) => p * MEX.BAR_H;
  return (
    <>
      <text className="mex__title" x={4} y={10}>
        参考策略 π_ref（空心）和最优策略 π*（实心）
      </text>
      <line className="mex__axis" x1={MEX.GROUP_X[0] - 22} y1={MEX.BAR_Y0} x2={MEX.GROUP_X[4] + 22} y2={MEX.BAR_Y0} />
      {ME_NAMES.map((name, a) => {
        const x = MEX.GROUP_X[a];
        return (
          <g key={name}>
            <rect className="mex__ref" x={x - MEX.BAR_W - 1} y={MEX.BAR_Y0 - bh(ME_REF[a])} width={MEX.BAR_W} height={bh(ME_REF[a])} />
            <text className="mex__tick" x={x} y={MEX.BAR_Y0 + 12} textAnchor="middle">
              {name}
            </text>
            <text className="mex__tick" x={x} y={MEX.BAR_Y0 + 24} textAnchor="middle">
              {`r = ${ME_R[a]}`}
            </text>
          </g>
        );
      })}
      <g className="mex__gibbs" data-hl="gibbs">
        {one.pi.map((p, a) => (
          <rect key={a} className="mex__pi" x={MEX.GROUP_X[a] + 1} y={MEX.BAR_Y0 - bh(p)} width={MEX.BAR_W} height={bh(p)} />
        ))}
        {one.pi.map((p, a) => (
          <text key={`p${a}`} className="mex__prob" x={MEX.GROUP_X[a] + 1 + MEX.BAR_W / 2} y={MEX.BAR_Y0 - bh(Math.max(p, ME_REF[a])) - 3} textAnchor="middle">
            {meFmt(p, 2)}
          </text>
        ))}
      </g>
    </>
  );
}

/** 两步：一棵深度 2 的树，内部节点写 soft 价值（右边灰字是不加正则时的 max），边上写 π*，叶子写回答、reward 和这条回答的概率 */
function TwoStep({ beta }: { beta: number }) {
  const t = meTree(beta);
  const [rx, ry] = MEX.ROOT;
  const nodes = [
    { x: rx, y: ry, v: t.v.s0, hard: HARD.s0 },
    { x: MEX.MID[0][0], y: MEX.MID[0][1], v: t.v.a, hard: HARD.a },
    { x: MEX.MID[1][0], y: MEX.MID[1][1], v: t.v.b, hard: HARD.b },
  ];
  const edges = [
    { x1: rx, y1: ry, x2: MEX.MID[0][0], y2: MEX.MID[0][1], label: `a ${meFmt(t.pi.s0[0], 2)}`, first: true },
    { x1: rx, y1: ry, x2: MEX.MID[1][0], y2: MEX.MID[1][1], label: `b ${meFmt(t.pi.s0[1], 2)}`, first: true },
    ...ME_SEQS.map((y, i) => {
      const mid = MEX.MID[i < 2 ? 0 : 1];
      const p = (i < 2 ? t.pi.a : t.pi.b)[i % 2];
      return { x1: mid[0], y1: mid[1], x2: MEX.LEAF_X[i], y2: MEX.LEAF_Y - 10, label: `${y[1]} ${meFmt(p, 2)}`, first: false };
    }),
  ];
  const edgeLabel = (e: (typeof edges)[number]) => {
    const left = e.x2 < e.x1;
    return (
      <text key={e.label + e.x2} className="mex__elabel" x={(e.x1 + e.x2) / 2 + (left ? -5 : 5)} y={(e.y1 + e.y2) / 2} textAnchor={left ? 'end' : 'start'}>
        {e.label}
      </text>
    );
  };
  return (
    <>
      <text className="mex__title" x={4} y={10}>
        两步的树：节点里是 soft 价值，边上是 π*
      </text>
      {edges.map((e) => (
        <line key={`e${e.x2}${e.y2}`} className="mex__edge" x1={e.x1} y1={e.y1} x2={e.x2} y2={e.y2} />
      ))}
      <g className="mex__first" data-hl="first">
        {edges.filter((e) => e.first).map(edgeLabel)}
      </g>
      {edges.filter((e) => !e.first).map(edgeLabel)}
      <g className="mex__backup" data-hl="backup">
        {nodes.map((n) => (
          <g key={n.x}>
            <circle className="mex__node" cx={n.x} cy={n.y} r={MEX.NODE_R} />
            <text className="mex__v" x={n.x} y={n.y + 3} textAnchor="middle">
              {meFmt(n.v)}
            </text>
            <text className="mex__hard" x={n.x + MEX.NODE_R + 3} y={n.y + 3}>
              {`max ${n.hard}`}
            </text>
          </g>
        ))}
      </g>
      <g className="mex__seq" data-hl="seq">
        {ME_SEQS.map((y, i) => (
          <g key={y}>
            <text className="mex__tick" x={MEX.LEAF_X[i]} y={MEX.LEAF_Y} textAnchor="middle">
              {`${y}，R = ${ME_LEAF[y]}`}
            </text>
            <text className="mex__prob" x={MEX.LEAF_X[i]} y={MEX.LEAF_Y + 12} textAnchor="middle">
              {`p = ${meFmt(t.seq[y], 2)}`}
            </text>
          </g>
        ))}
      </g>
    </>
  );
}

/**
 * 一步（默认）：5 个回答的 π_ref（空心柱）和 π* ∝ π_ref·e^{r/β}（主色实心柱）。两步：词表 {a, b}、长度 2 的确定树，
 * 内部节点的圆里是 soft 价值、右边灰字是不加正则时的 max，边上是按子节点 soft 价值取的 π*，叶子写这条回答的概率。
 * 联动 key：gibbs（π* 的柱 ↔ maxent_rl.py 里 gibbs_policy 里加上 log π_ref 的一行）、soft（soft 价值那一行读数 ↔ soft_value 的 return）、
 * backup（树的内部节点和读数 ↔ soft_backup 里回传的一行）、seq（叶子和读数 ↔ sequence_probs 里一路乘的一行）、
 * er、kl、first（各自的读数，first 还有根节点两条边上的 π*）。
 */
export function MaxEntPlot({ beta, tree }: Props) {
  const one = meOne(beta);
  const t = meTree(beta);
  return (
    <div className="mex" data-beta={String(beta)} data-tree={tree ? '1' : '0'}>
      <Board
        width={MEX.W}
        height={MEX.H}
        label={
          tree
            ? `两步的树，β = ${beta}：soft 价值 V(s₀) = ${meFmt(t.v.s0)}，V(s_a) = ${meFmt(t.v.a)}，V(s_b) = ${meFmt(t.v.b)}；第一步选 a 的概率 ${meFmt(t.pi.s0[0])}`
            : `一步，β = ${beta}：π* = (${one.pi.map((p) => meFmt(p, 2)).join(', ')})，期望 reward ${meFmt(one.er)}，KL ${meFmt(one.kl)}，soft 价值 ${meFmt(one.v)}`
        }
      >
        {tree ? <TwoStep beta={beta} /> : <OneStep beta={beta} />}
      </Board>
      {tree ? (
        <div className="mex__read mono">
          <p className="mex__row" data-hl="backup">
            {'soft 价值 V(s_a) = '}
            <b data-v="va">{meFmt(t.v.a)}</b>
            {'，V(s_b) = '}
            <b data-v="vb">{meFmt(t.v.b)}</b>
            {'，V(s₀) = '}
            <b data-v="v0">{meFmt(t.v.s0)}</b>
            {`（不加正则时 ${HARD.a}、${HARD.b}、${HARD.s0}）`}
          </p>
          <p className="mex__row" data-hl="first">
            {'第一步选 a 的概率 π*(a | s₀) = '}
            <b data-v="pa">{meFmt(t.pi.s0[0])}</b>
            {t.v.a > t.v.b ? '（V(s_a) 更大）' : '（V(s_b) 更大）'}
          </p>
          <p className="mex__row" data-hl="seq">
            {'aa、ab、ba、bb 的概率 '}
            <b data-v="seq">{ME_SEQS.map((y) => meFmt(t.seq[y], 2)).join('、')}</b>
            {'，期望 reward '}
            <b data-v="ter">{meFmt(t.er)}</b>
          </p>
        </div>
      ) : (
        <div className="mex__read mono">
          <p className="mex__row" data-hl="er">
            {'期望 reward E_π*[r] = '}
            <b data-v="er">{meFmt(one.er)}</b>
            {`（π_ref 下是 ${meFmt(REF_ER)}）`}
          </p>
          <p className="mex__row" data-hl="kl">
            {'KL(π*‖π_ref) = '}
            <b data-v="kl">{meFmt(one.kl)}</b>
            {'，熵 H(π*) = '}
            <b data-v="h">{meFmt(one.h)}</b>
            {`（π_ref 的熵是 ${meFmt(REF_H)}）`}
          </p>
          <p className="mex__row" data-hl="soft">
            {'soft 价值 β log Z = '}
            <b data-v="v">{meFmt(one.v)}</b>
            {`，E[r] − β·KL = ${meFmt(one.er)} − ${beta} × ${meFmt(one.kl)} = `}
            <b data-v="ident">{meFmt(one.er - beta * one.kl)}</b>
          </p>
        </div>
      )}
    </div>
  );
}

/** 拖 β，看 KL 正则的最优策略从 reward 最高的回答移回参考策略；切到两步，看 soft Bellman 怎样一层层往上传（maxent-rl 页「图示」） */
export default function MaxEntExplorer() {
  return (
    <Explorable
      label="KL 正则的最优策略：拖动 β，看一步的 5 个回答上 π* 怎样在 reward 和参考策略之间折中；切到两步，看一棵小树上的 soft Bellman 回传"
      params={[
        { key: 'tree', label: '例子', min: 0, max: 1, initial: 0, format: (v) => (v ? '两步' : '一步') },
        { key: 'beta', label: 'β', min: 0, max: ME_BETAS.length - 1, initial: ME_INIT, format: (v) => String(ME_BETAS[v]) },
      ]}
    >
      {({ tree, beta }) => (
        <>
          <MaxEntPlot beta={ME_BETAS[beta]} tree={tree === 1} />
          <p className="mex__note">
            {`一步：5 个回答的 reward 是 ${ME_R.join('、')}，参考策略 π_ref = (${ME_REF.join(', ')})，reward 最高的回答它很少给。β 小时 π* 集中到 reward 最高的回答，β 大时回到 π_ref。两步：每个节点的 π_ref 都是 ½、½，所以就是熵正则（α = β）；每个节点按子节点的 soft 价值取 Gibbs 策略，一路乘下来的概率和整条回答的闭式解 π_ref(y)e^{R(y)/β}/Z 一样。精确算出。示意。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
