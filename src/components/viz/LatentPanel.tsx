import { extraPositions, feedPath, LAT, LAT_H, LAT_IN_Y, latentColumns, latX, LOOP_X, loopBlocks, loopBlockY, LOOPS, THOUGHTS, type LatentKind } from '../../lib/latent-panels';
import { arrowHead } from '../../lib/viz-layout';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: LatentKind;
}

const LABEL: Record<LatentKind, string> = {
  cot: `CoT：每个位置的最后一层采样出一个 token，写回下一个位置的输入；写回 ${THOUGHTS} 次以后写出答案，序列多出 ${THOUGHTS} 个位置`,
  continuous: `连续思维：不采样，最后一层的隐状态直接写回下一个位置的输入；写回 ${THOUGHTS} 次以后写出答案，序列多出 ${THOUGHTS} 个位置`,
  loop: `循环深度：同一个位置上，前段之后把同一个循环块走 ${LOOPS} 遍，再经过后段写出答案，序列长度不变`,
};

const FEED: Record<Exclude<LatentKind, 'loop'>, string> = { cot: '采样出的 token', continuous: '最后一层的隐状态' };

/** 写回的东西：token 是文字，隐状态是 4 格的小向量 */
function Item({ kind, text, x, y, cls, hl }: { kind: 'prompt' | 'token' | 'vector' | 'answer'; text: string; x: number; y: number; cls: string; hl?: string }) {
  if (kind === 'vector') {
    return <Block x={x - LAT.VEC_W / 2} y={y - LAT.VEC_H / 2} w={LAT.VEC_W} h={LAT.VEC_H} tone="accent" cells={4} hl={hl} className={`${cls} lat__vec`} />;
  }
  return (
    <text className={`${cls} lat__tok${kind === 'token' ? ' lat__tok--mid' : ''}`} x={x} y={y} textAnchor="middle" dominantBaseline="central">
      {text}
    </text>
  );
}

/**
 * latent-reasoning 页 Compare 面板（静态）：CoT、连续思维按位置展开，每一列是一个位置、一个方块是 L 层；循环深度只有一个位置，竖着画前段、r 遍循环块和后段。
 * 联动 key：feed（CoT 和连续思维的写回箭头、读数的第一行和维度表的「中间结果」一列 ↔ latent_reasoning.py 里 continuous_thoughts 写回的一行）；
 * loop（循环面板的循环块和括号、读数的第一行 ↔ looped_forward 里循环块的一行）；len（三个面板读数的第二行和「序列变长吗」一列）。
 */
export default function LatentPanel({ kind }: Props) {
  return (
    <div className="lat" data-lat={kind}>
      <Board width={LAT.W} height={LAT_H} label={LABEL[kind]} framed={false}>
        {kind === 'loop' ? <LoopBody /> : <UnrolledBody kind={kind} />}
      </Board>
      <div className="lat__read mono">
        {kind === 'loop' ? (
          <p className="lat__row" data-hl="loop">
            {'同一个循环块走 '}
            <b data-v="loop">{String(LOOPS)}</b>
            {' 遍'}
          </p>
        ) : (
          <p className="lat__row" data-hl="feed">
            {'写回：'}
            <b data-v="feed">{FEED[kind]}</b>
          </p>
        )}
        <p className="lat__row" data-hl="len">
          {'序列多出 '}
          <b data-v="len">{String(extraPositions(kind))}</b>
          {' 个位置'}
        </p>
      </div>
    </div>
  );
}

function UnrolledBody({ kind }: { kind: Exclude<LatentKind, 'loop'> }) {
  const cols = latentColumns(kind);
  return (
    <>
      {cols.map((c, i) => {
        const x = latX(i);
        const cx = x + LAT.COL_W / 2;
        return (
          <g key={i} className="lat__col">
            <Block x={x} y={LAT.TOP} w={LAT.COL_W} h={LAT.BLOCK_H} tone="muted" label="L 层" className="lat__layers" />
            <Item kind={c.input.kind} text={c.input.text} x={cx} y={LAT_IN_Y} cls="lat__in" />
            <Item kind={c.output.kind} text={c.output.text} x={cx} y={LAT.OUT_Y} cls="lat__out" />
          </g>
        );
      })}
      {cols.slice(0, -1).map((_, i) => {
        const p = feedPath(i);
        const tip = arrowHead(p.from.x, p.from.y, p.end.x, p.end.y, 6);
        const d = `${p.d} H ${tip.base.x}`;
        return (
          <g key={`f${i}`} className="lat__feed" data-hl="feed">
            <path className="lat__hit" d={d} />
            <path className="lat__line" d={d} />
            <polygon className="lat__head" points={tip.points} />
          </g>
        );
      })}
    </>
  );
}

function LoopBody() {
  const blocks = loopBlocks(LOOPS);
  const cx = LAT.W / 2;
  const recur = blocks.flatMap((b, j) => (b.role === 'recur' ? [loopBlockY(j, LOOPS)] : []));
  const top = recur[recur.length - 1].y;
  const bottom = recur[0].y + recur[0].h;
  const bx = LOOP_X + LAT.LOOP_W + 3;
  const bracket = `M ${bx} ${top} h ${LAT.BRACKET} V ${bottom} h ${-LAT.BRACKET}`;
  return (
    <>
      {blocks.map((b, j) => {
        const { y, h } = loopBlockY(j, LOOPS);
        const on = b.role === 'recur';
        return (
          <Block
            key={j}
            x={LOOP_X}
            y={y}
            w={LAT.LOOP_W}
            h={h}
            tone={on ? 'accent' : 'muted'}
            label={b.label}
            hl={on ? 'loop' : undefined}
            className={`lat__blk lat__blk--${b.role}`}
          />
        );
      })}
      <g className="lat__bracket" data-hl="loop">
        <path className="lat__hit" d={bracket} />
        <path className="lat__line" d={bracket} />
        <text className="lat__times" x={bx + LAT.BRACKET + 4} y={(top + bottom) / 2} dominantBaseline="central">
          {`× ${LOOPS}`}
        </text>
      </g>
      <text className="lat__in lat__tok" x={cx} y={LAT_IN_Y} textAnchor="middle" dominantBaseline="central">
        题
      </text>
      <text className="lat__out lat__tok" x={cx} y={LAT.OUT_Y} textAnchor="middle" dominantBaseline="central">
        答
      </text>
    </>
  );
}
