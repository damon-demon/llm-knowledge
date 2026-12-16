import { HYB, HYB_H, HYBRID, hybY, leftCx, rightCx, SKIP_ROWS, THINK_ROWS, THINK_STEPS, type HybridKind } from '../../lib/hybrid-panels';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: HybridKind;
}

const LABEL: Record<HybridKind, string> = {
  switch: `用户开关：用户在提示里加标记，按标记思考或不思考；不思考时写一个空的思考块，接着作答；额外开销${HYBRID.switch.cost}`,
  self: `模型自己选：模型写的第一个 token 决定，第一个 token 是 </think> 就不思考、直接作答；额外开销${HYBRID.self.cost}`,
  route: `外部路由：模型外面的路由器先读模型对题目的表示，再选思考或不思考的模式；额外开销是${HYBRID.route.cost}`,
};

/**
 * hybrid-thinking 页 Compare 面板（静态）：上面是题目和做决定的一格，下面分成两边，左边思考（写几步推理再作答），右边不思考（直接作答）。
 * 联动 key：who（做决定的一格、读数的第一行和维度表的「谁来决定」一列）；skip（不思考那一边的第一格：空思考块、</think>、不思考模式）；cost（读数的第二行和「额外开销」一列）。
 * 本页没有手撕，key 只连图、读数和维度表。
 */
export default function HybridPanel({ kind }: Props) {
  const s = HYBRID[kind];
  const decBottom = HYB.DEC_Y + HYB.DEC_H;
  const decCx = HYB.DEC_X + HYB.DEC_W / 2;
  return (
    <div className="hyb" data-hyb={kind}>
      <Board width={HYB.W} height={HYB_H} label={LABEL[kind]} framed={false}>
        <Block x={HYB.X0} y={0} w={HYB.W - 2 * HYB.X0} h={HYB.Q_H} label={s.question} className="hyb__q" />
        <line className="hyb__edge" x1={decCx} y1={HYB.Q_H} x2={decCx} y2={HYB.DEC_Y} />
        <Block x={HYB.DEC_X} y={HYB.DEC_Y} w={HYB.DEC_W} h={HYB.DEC_H} tone="accent" hl="who" dashed={s.external} label={s.decide} className={s.external ? 'hyb__dec hyb__dec--ext' : 'hyb__dec'} />
        <line className="hyb__edge" x1={decCx} y1={decBottom} x2={leftCx} y2={hybY(0)} />
        <line className="hyb__edge" x1={decCx} y1={decBottom} x2={rightCx} y2={hybY(0)} />
        <text className="hyb__branch" x={HYB.X0 + 14} y={HYB.LABEL_Y} textAnchor="middle" dominantBaseline="central">
          思考
        </text>
        <text className="hyb__branch" x={HYB.W - HYB.X0 - 16} y={HYB.LABEL_Y} textAnchor="middle" dominantBaseline="central">
          不思考
        </text>
        {Array.from({ length: THINK_ROWS }, (_, r) => {
          const first = r === 0;
          const last = r === THINK_ROWS - 1;
          return (
            <g key={`t${r}`}>
              {r > 0 && <line className="hyb__edge" x1={leftCx} y1={hybY(r - 1) + HYB.NODE_H} x2={leftCx} y2={hybY(r)} />}
              <Block
                x={HYB.X0}
                y={hybY(r)}
                w={HYB.COL_W}
                h={HYB.NODE_H}
                label={first ? s.think : last ? '答案' : undefined}
                className={first ? 'hyb__start' : last ? 'hyb__ans' : 'hyb__step'}
              />
            </g>
          );
        })}
        {Array.from({ length: SKIP_ROWS }, (_, r) => (
          <g key={`s${r}`}>
            {r > 0 && <line className="hyb__edge" x1={rightCx} y1={hybY(r - 1) + HYB.NODE_H} x2={rightCx} y2={hybY(r)} />}
            {r === 0 ? (
              <Block x={HYB.RIGHT_X} y={hybY(0)} w={HYB.COL_W} h={HYB.NODE_H} tone="accent" hl="skip" label={s.skip} className="hyb__skip" />
            ) : (
              <Block x={HYB.RIGHT_X} y={hybY(r)} w={HYB.COL_W} h={HYB.NODE_H} label="答案" className="hyb__ans" />
            )}
          </g>
        ))}
        <text className="hyb__note" x={rightCx} y={hybY(SKIP_ROWS) + HYB.NODE_H / 2} textAnchor="middle" dominantBaseline="central">
          {`少写 ${THINK_STEPS} 格`}
        </text>
      </Board>
      <div className="hyb__read mono">
        <p className="hyb__row" data-hl="who">
          {'谁决定：'}
          <b data-v="who">{s.who}</b>
        </p>
        <p className="hyb__row" data-hl="cost">
          {'额外开销：'}
          <b data-v="cost">{s.cost}</b>
        </p>
      </div>
    </div>
  );
}
