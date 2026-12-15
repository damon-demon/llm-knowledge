import { AC, ACT_NAME, ACT_OF, ACTS, acX, acY, actPath, FB, FFN_NAME, ffnMatrices, ffnParams, ffnWidth, type FfnKind, type FfnMatrix } from '../../lib/ffn-blocks';
import { Arrow } from './primitives/Arrow';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: FfnKind;
}

const WHERE: Record<FfnKind, string> = {
  relu: '升到 4d，过 ReLU，再降回 d，共 2 个矩阵',
  swiglu: '两路升到 8d/3，gate 那一路过 SiLU，逐元素相乘后降回 d，共 3 个矩阵',
};
const HIDDEN: Record<FfnKind, string> = { relu: '4d', swiglu: '8d/3' };
const SUM: Record<FfnKind, string> = { relu: '2 × 4d²', swiglu: '3 × 8d²/3' };

/** 一个矩阵方块，形状写在旁边：side 是 'left' 时写在左边（gate 那一路），否则写在右边 */
function Matrix({ m, cx, y, side = 'right' }: { m: FfnMatrix; cx: number; y: number; side?: 'left' | 'right' }) {
  const w = ffnWidth(m);
  return (
    <>
      <Block x={cx - w / 2} y={y} w={w} h={FB.D} tone={m.hl === 'gate' ? 'accent' : 'muted'} hl={m.hl} label={m.name} className={`ffb__mat ffb__mat--${m.hl}`} />
      <text className="ffb__shape" x={side === 'left' ? cx - w / 2 - 4 : cx + w / 2 + 4} y={y + FB.D / 2} textAnchor={side === 'left' ? 'end' : 'start'} dominantBaseline="central">
        {m.shape}
      </text>
    </>
  );
}

/**
 * ReLU FFN 或 SwiGLU FFN 的方框图（由下往上：输入 → 升维 → 激活 → 降维 → 输出），下面是激活函数的小图（本结构的主色，另外两种灰色）。
 * 方块的宽度正比于隐藏维度、高度正比于 d，面积正比于参数量。
 * 联动 key：gate（W_gate 和 SiLU）、up（升维矩阵）、down（降维矩阵）。
 */
export default function FfnBlock({ kind }: Props) {
  const mats = ffnMatrices(kind);
  const down = mats[mats.length - 1];
  const { CX, GX, UX, D, DOWN_Y, UP_Y, ACT_Y, ACT_W, ACT_H, MUL_Y, MUL_R, SPLIT_Y, H } = FB;
  const actTop = ACT_Y - ACT_H / 2;
  const actBottom = ACT_Y + ACT_H / 2;
  const own = ACT_OF[kind];
  return (
    <div className="ffb" data-ffb={kind}>
      <Board width={FB.W} height={H} label={`${FFN_NAME[kind]}：${WHERE[kind]}`} framed={false}>
        <text className="ffb__io" x={CX} y={8} textAnchor="middle">输出</text>
        <text className="ffb__io" x={CX} y={H - 2} textAnchor="middle">输入 x</text>
        <Arrow x1={CX} y1={DOWN_Y} x2={CX} y2={12} />
        <Matrix m={down} cx={CX} y={DOWN_Y} />
        {kind === 'relu' ? (
          <>
            <Arrow x1={CX} y1={actTop} x2={CX} y2={DOWN_Y + D} />
            <Block x={CX - ACT_W / 2} y={actTop} w={ACT_W} h={ACT_H} label="ReLU" className="ffb__act" />
            <Arrow x1={CX} y1={UP_Y} x2={CX} y2={actBottom} />
            <Matrix m={mats[0]} cx={CX} y={UP_Y} />
            <Arrow x1={CX} y1={H - 12} x2={CX} y2={UP_Y + D} />
          </>
        ) : (
          <>
            <Arrow x1={CX} y1={MUL_Y - MUL_R} x2={CX} y2={DOWN_Y + D} />
            <g className="ffb__mul">
              <circle cx={CX} cy={MUL_Y} r={MUL_R} />
              <circle className="ffb__dot" cx={CX} cy={MUL_Y} r={1.6} />
            </g>
            {/* gate 那一路：W_gate → SiLU → ⊙ */}
            <Arrow x1={GX} y1={actTop} x2={GX} y2={MUL_Y} head={false} />
            <Arrow x1={GX} y1={MUL_Y} x2={CX - MUL_R} y2={MUL_Y} />
            <Block x={GX - ACT_W / 2} y={actTop} w={ACT_W} h={ACT_H} tone="accent" hl="gate" label="SiLU" className="ffb__act" />
            <Arrow x1={GX} y1={UP_Y} x2={GX} y2={actBottom} />
            <Matrix m={mats[0]} cx={GX} y={UP_Y} side="left" />
            {/* up 那一路：W_up → ⊙ */}
            <Arrow x1={UX} y1={UP_Y} x2={UX} y2={MUL_Y} head={false} />
            <Arrow x1={UX} y1={MUL_Y} x2={CX + MUL_R} y2={MUL_Y} />
            <Matrix m={mats[1]} cx={UX} y={UP_Y} />
            {/* 输入分成两路 */}
            <Arrow x1={CX} y1={H - 12} x2={CX} y2={SPLIT_Y} head={false} />
            <Arrow x1={GX} y1={SPLIT_Y} x2={UX} y2={SPLIT_Y} head={false} />
            <Arrow x1={GX} y1={SPLIT_Y} x2={GX} y2={UP_Y + D} />
            <Arrow x1={UX} y1={SPLIT_Y} x2={UX} y2={UP_Y + D} />
          </>
        )}
      </Board>
      <Board width={AC.W} height={AC.H} label={`激活函数：${ACT_NAME[own]}（主色），以及 ${ACTS.filter((a) => a !== own).map((a) => ACT_NAME[a]).join('、')}（灰色）`} framed={false}>
        <text className="ffb__tick" x={4} y={AC.Y1 + 6}>激活函数</text>
        <line className="ffb__axis" x1={AC.X0} y1={acY(0)} x2={AC.X1} y2={acY(0)} />
        <line className="ffb__axis" x1={acX(0)} y1={AC.Y0} x2={acX(0)} y2={AC.Y1} />
        <text className="ffb__tick" x={AC.X0} y={acY(0) + 10} textAnchor="middle">−4</text>
        <text className="ffb__tick" x={acX(0) + 3} y={acY(0) + 10}>0</text>
        {ACTS.filter((a) => a !== own).map((a) => (
          <path key={a} className={`ffb__curve ffb__curve--${a}`} d={actPath(a)} />
        ))}
        <path className={`ffb__curve ffb__curve--${own} ffb__curve--own`} d={actPath(own)} />
        <text className="ffb__own" x={AC.X1 + 4} y={acY(1.2)} dominantBaseline="central">
          {ACT_NAME[own]}
        </text>
      </Board>
      <p className="ffb__val">
        {mats.length} 个矩阵 · 隐藏维度 <b data-v="hidden">{HIDDEN[kind]}</b> · 参数 {SUM[kind]} = <b data-v="params">{Number(ffnParams(kind).toFixed(6))}d²</b>
      </p>
    </div>
  );
}
