import { cellY, colX, COT, COT_H, COT_IN_Y, COT_W, cotColumns, generatedTokens, LAYERS, serialDepth, writeBackPath, type CotKind } from '../../lib/cot-depth';
import { arrowHead } from '../../lib/viz-layout';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: CotKind;
}

/**
 * chain-of-thought 页 Compare 面板（静态）：每一列是一个位置，每列 L 个方块是 L 层，下面是输入 token，上面是这一列生成的 token。
 * 主色方块是答案之前最长的串行路径；CoT 面板里的折线箭头把生成的 token 写回下一列的输入。
 * 联动 key：depth（路径上的方块、写回箭头、读数的第一行和维度表的「串行深度」列）；tokens（生成的 token、读数的第二行和「生成的 FLOPs」列）。
 */
export default function CotPanel({ kind }: Props) {
  const cols = cotColumns(kind);
  const gen = generatedTokens(kind);
  const depth = serialDepth(LAYERS, gen);
  const outs = cols.flatMap((c) => (c.output ? [c.output] : []));
  const layers = Array.from({ length: LAYERS }, (_, j) => j);
  const label =
    kind === 'direct'
      ? `直接回答：读完题目 23×17= 后在最后一个位置的 ${LAYERS} 层里直接给出 391，答案之前的串行深度是 ${depth} 层`
      : `CoT：先写出 230 和 161，每个写出的 token 写回下一个位置的输入，答案之前的串行深度是 ${LAYERS} × ${gen} = ${depth} 层`;
  return (
    <div className="cot" data-cot={kind}>
      <Board width={COT_W} height={COT_H} label={label} framed={false}>
        {cols.map((c, i) => {
          const x = colX(i);
          const cx = x + COT.COL_W / 2;
          return (
            <g key={i} className="cot__col">
              {layers.map((j) => (
                <Block
                  key={j}
                  x={x}
                  y={cellY(j)}
                  w={COT.COL_W}
                  h={COT.CELL_H}
                  tone={c.onPath ? 'accent' : 'muted'}
                  hl={c.onPath ? 'depth' : undefined}
                  className={c.onPath ? 'cot__cell cot__cell--path' : 'cot__cell'}
                />
              ))}
              <text className="cot__in" x={cx} y={COT_IN_Y} textAnchor="middle" dominantBaseline="central">
                {c.input}
              </text>
              {c.output && (
                <text className="cot__out" data-hl="tokens" x={cx} y={COT.OUT_Y} textAnchor="middle" dominantBaseline="central">
                  {c.output}
                </text>
              )}
            </g>
          );
        })}
        {cols.slice(0, -1).map((c, i) => {
          if (!c.output) return null;
          const p = writeBackPath(i);
          const tip = arrowHead(p.from.x, p.from.y, p.end.x, p.end.y, 6);
          return (
            <g key={`b${i}`} className="cot__back" data-hl="depth">
              <path className="cot__line" d={`${p.d} H ${tip.base.x}`} />
              <polygon className="cot__head" points={tip.points} />
            </g>
          );
        })}
      </Board>
      <div className="cot__read mono">
        <p className="cot__row" data-hl="depth">
          {'答案之前的串行深度：'}
          <b data-v="depth">{String(depth)}</b>
          {kind === 'direct' ? ' 层' : ` 层（${LAYERS} × ${gen}）`}
        </p>
        <p className="cot__row" data-hl="tokens">
          {'生成的 token：'}
          <b data-v="tokens">{String(gen)}</b>
          {` 个（${outs.join('、')}）`}
        </p>
      </div>
    </div>
  );
}
