import { cellOf, finePairs, scoreText, SP, SP_B, SP_IMP, SP_T, SP_TOPK_BLOCKS, SP_TOPK_TOKENS, SP_WINDOW, spX, spY, type SpCell, type SpKind } from '../../lib/sparse-attention';
import { Board } from './primitives/Board';

interface Props {
  kind: SpKind;
}

const LABEL: Record<SpKind, string> = {
  nsa: `NSA：16 个 token、块长 ${SP_B}；压缩分支粗读每个完整的块，选择分支读当前块和另 1 块，滑动窗口读最近 ${SP_WINDOW} 个 token，逐个读 ${finePairs('nsa')} 对`,
  moba: `MoBA：16 个 token、块长 ${SP_B}；每个 query 读 ${SP_TOPK_BLOCKS} 块，当前块必选，另按 q 和块内 key 均值的内积选 1 块，逐个读 ${finePairs('moba')} 对`,
  dsa: `DSA：16 个 token；lightning indexer 给看得见的每个 token 打分，每个 query 读打分最高的 ${SP_TOPK_TOKENS} 个，逐个读 ${finePairs('dsa')} 对`,
};

/** 每一类格子画在自己的 g 里；能联动的写上 data-hl */
const GROUPS: { cell: SpCell; hl?: string }[] = [
  { cell: 'future' },
  { cell: 'skip' },
  { cell: 'cmp' },
  { cell: 'block', hl: 'block' },
  { cell: 'win', hl: 'win' },
  { cell: 'token', hl: 'token' },
];

/**
 * sparse-attention 页 Compare 面板（静态）：16 × 16 的格子里，行是 query、列是 key，虚线格看不见（j > i）。
 * 最上面一行是每个 key 自己的打分（颜色越浓越高）：key 0 是开头的 token，key 9 是孤立的高分 token。
 * 主色是选中的块（NSA、MoBA）或选中的 token（DSA），绿色是 NSA 的滑动窗口，紫色是 NSA 只经过压缩分支粗读的块，灰色是不读的格子。
 * 联动 key：block（NSA、MoBA 选中的块 ↔ sparse_attention.py 里 block_topk_mask 选块的一行）；token（DSA 选中的 token ↔ token_topk_mask 选 token 的一行）；
 * win（NSA 的滑动窗口，只在图里）；kv（三个面板「KV 存 16 个 token」那一行 ↔ sparse_attention 里算全部打分的一行）。
 */
export default function SparseMaskPanel({ kind }: Props) {
  const cells = Array.from({ length: SP_T * SP_T }, (_, n) => ({ i: Math.floor(n / SP_T), j: n % SP_T }));
  return (
    <div className="spx" data-spx={kind}>
      <Board width={SP.W} height={SP.H} label={LABEL[kind]} framed={false}>
        <g className="spx__imp">
          {SP_IMP.map((v, j) => (
            <rect key={j} className="spx__key" data-j={j} x={spX(j)} y={SP.IMP_Y} width={SP.CELL} height={SP.CELL} fillOpacity={v} />
          ))}
        </g>
        {GROUPS.map(({ cell, hl }) => {
          const own = cells.filter((c) => cellOf(kind, c.i, c.j) === cell);
          if (own.length === 0) return null;
          return (
            <g key={cell} className={`spx__g spx__g--${cell}`} data-hl={hl}>
              {own.map((c) => (
                <rect key={`${c.i}-${c.j}`} className={`spx__cell spx__cell--${cell}`} data-i={c.i} data-j={c.j} x={spX(c.j)} y={spY(c.i)} width={SP.CELL} height={SP.CELL} />
              ))}
            </g>
          );
        })}
      </Board>
      <div className="spx__read mono">
        <p className="spx__row">
          {'逐个读 '}
          <b data-v="fine">{String(finePairs(kind))}</b>
          {' 对'}
        </p>
        <p className="spx__row" data-v="score">
          {scoreText(kind)}
        </p>
        <p className="spx__row" data-hl="kv">
          {'KV 存 '}
          <b data-v="kv">{String(SP_T)}</b>
          {' 个 token'}
        </p>
      </div>
    </div>
  );
}
