import { allocate, blockNotes, freeBlocks, kvSlots, PKV, PKV_BLOCK, PKV_BLOCKS, PKV_MAX_LEN, pkvCells, pkvX, pkvY, promptSlots, rowLabel, wasted, type PkvCell, type PkvKind } from '../../lib/paged-attention';
import { Board } from './primitives/Board';

interface Props {
  kind: PkvKind;
}

const LABEL: Record<PkvKind, string> = {
  contiguous: `连续：A、B、C 三个序列各按最大长度 ${PKV_MAX_LEN} 预留一段连续的槽，各用了 7 个，没用上的 ${wasted('contiguous').internal} 个是内部碎片，最后剩下的 ${wasted('contiguous').external} 个槽放不下下一个请求`,
  paged: `分页：块长 ${PKV_BLOCK}，三个序列各占 2 块，块在显存里不必连续（A 的两块是块 0 和块 5），靠块表找到；只有每个序列最后一块空着 1 个槽，还剩 ${freeBlocks('paged')} 块空闲`,
  cow: `分页加写时复制：C 从 B fork，提示的第一块由 B、C 共用，引用计数 2；B 往没填满的共用块里写之前先复制了一份；一共占 5 块，还剩 ${freeBlocks('cow')} 块空闲`,
};

/** 每一类格子画在自己的 g 里；能联动的写上 data-hl（碎片两类都连 waste） */
const GROUPS: { cell: PkvCell; hl?: string }[] = [
  { cell: 'a' },
  { cell: 'r2' },
  { cell: 'shared', hl: 'shared' },
  { cell: 'copy', hl: 'cow' },
  { cell: 'waste', hl: 'waste' },
  { cell: 'ext', hl: 'waste' },
  { cell: 'free' },
];

const noteHl = (note: string): string | undefined => (note.includes('×') ? 'shared' : note.includes('复制') ? 'cow' : undefined);

/**
 * paged-attention 页 Compare 面板（静态）：8 行是 8 个物理块（连续做法里每行是 4 个相邻的槽），每行 4 个槽；
 * 格子里的数是这个 token 在自己序列里的位置，主色是请求 A，紫色是请求 2 的两个采样 B、C，警示色虚线是浪费的槽。
 * 联动 key：waste（浪费的槽、读数里的碎片那几行 ↔ 维度表的「浪费来源」一列，没有代码）；table（块表那一行 ↔ paged_attention.py 里按块表取块的一行）；
 * shared（共用的块和它的说明、引用计数那一行 ↔ fork 里引用计数加 1 的一行）；cow（复制出来的块和它的说明、写时复制那一行 ↔ append_token 里复制块的一行）。
 */
export default function PagedKvPanel({ kind }: Props) {
  const rows = pkvCells(kind);
  const notes = blockNotes(kind);
  const w = wasted(kind);
  const a = kind === 'contiguous' ? undefined : allocate(kind === 'cow');
  const table = (s: 'A' | 'B' | 'C') => (a ? a.tables[s].join('、') : '');
  return (
    <div className="pkv" data-pkv={kind}>
      <Board width={PKV.W} height={PKV.H} label={LABEL[kind]} framed={false}>
        <g className="pkv__head">
          <text x={PKV.X0 - 4} y={PKV.HEAD_Y} textAnchor="end">
            槽
          </text>
          {Array.from({ length: PKV_BLOCK }, (_, o) => (
            <text key={o} x={pkvX(o) + PKV.CW / 2} y={PKV.HEAD_Y} textAnchor="middle">
              {String(o)}
            </text>
          ))}
          <text x={PKV.NOTE_X} y={PKV.HEAD_Y}>
            存的是
          </text>
        </g>
        {Array.from({ length: PKV_BLOCKS }, (_, r) => (
          <text key={r} className="pkv__rowlabel" x={PKV.X0 - 4} y={pkvY(r) + PKV.CH - 4} textAnchor="end">
            {rowLabel(kind, r)}
          </text>
        ))}
        {GROUPS.map(({ cell, hl }) => {
          const own = rows.flatMap((row, r) => row.map((c, o) => ({ ...c, r, o }))).filter((c) => c.kind === cell);
          if (own.length === 0) return null;
          return (
            <g key={cell} className={`pkv__g pkv__g--${cell}`} data-hl={hl}>
              {own.map((c) => (
                <g key={`${c.r}-${c.o}`} className={`pkv__cell pkv__cell--${cell}`} data-bo={`${c.r}-${c.o}`}>
                  <rect x={pkvX(c.o)} y={pkvY(c.r)} width={PKV.CW} height={PKV.CH} rx={2} />
                  {c.text ? (
                    <text x={pkvX(c.o) + PKV.CW / 2} y={pkvY(c.r) + PKV.CH - 4} textAnchor="middle">
                      {c.text}
                    </text>
                  ) : null}
                </g>
              ))}
            </g>
          );
        })}
        {notes.map((note, r) =>
          note ? (
            <text key={r} className="pkv__note" data-hl={noteHl(note)} x={PKV.NOTE_X} y={pkvY(r) + PKV.CH - 4}>
              {note}
            </text>
          ) : null,
        )}
      </Board>
      <div className="pkv__read mono">
        <p className="pkv__row">
          {'存了 KV 的槽 '}
          <b data-v="kv">{String(kvSlots(kind))}</b>
          {` / ${PKV_BLOCKS * PKV_BLOCK}`}
        </p>
        {kind === 'contiguous' ? (
          <>
            <p className="pkv__row" data-hl="waste">
              {`按最大长度 ${PKV_MAX_LEN} 预留，没用上的 `}
              <b data-v="internal">{String(w.internal)}</b>
              {' 个槽是内部碎片'}
            </p>
            <p className="pkv__row" data-hl="waste">
              {'最后剩 '}
              <b data-v="external">{String(w.external)}</b>
              {` 个槽，放不下下一个要 ${PKV_MAX_LEN} 个槽的请求（外部碎片）`}
            </p>
          </>
        ) : (
          <>
            <p className="pkv__row" data-hl="waste">
              {'每个序列最后一块没填满，空着 '}
              <b data-v="internal">{String(w.internal)}</b>
              {' 个槽'}
            </p>
            <p className="pkv__row">
              {'空闲 '}
              <b data-v="free">{String(freeBlocks(kind))}</b>
              {' 块，哪个序列都能接着用'}
            </p>
          </>
        )}
        <p className="pkv__row">
          {'请求 2 的提示占 '}
          <b data-v="prompt">{String(promptSlots(kind))}</b>
          {' 个槽'}
        </p>
        {kind === 'cow' && a ? (
          <>
            <p className="pkv__row" data-hl="cow">
              {'写时复制 '}
              <b data-v="copies">{String(a.copies.length)}</b>
              {` 次：B 写新 token 之前，先把共用的块 ${a.copies[0][0]} 复制成块 ${a.copies[0][1]}`}
            </p>
            <p className="pkv__row" data-hl="shared">
              {`块 ${a.tables.C[0]} 由 B、C 共用，引用计数 `}
              <b data-v="ref">{String(a.ref[a.tables.C[0]])}</b>
            </p>
          </>
        ) : null}
        {a ? (
          <p className="pkv__row" data-hl="table">
            {'块表 A '}
            <b data-v="ta">{table('A')}</b>
            {' · B '}
            <b data-v="tb">{table('B')}</b>
            {' · C '}
            <b data-v="tc">{table('C')}</b>
          </p>
        ) : null}
      </div>
    </div>
  );
}
