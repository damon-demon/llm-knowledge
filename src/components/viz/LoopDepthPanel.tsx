import { cellOf, kvEntries, layerCount, LP, LP_BLOCK, LP_R, LP_ROWS, LP_T, lpX, lpY, rowLabel, tokenLayers, uniqueLayers, type LpCell, type LpKind } from '../../lib/looped';
import { Board } from './primitives/Board';

interface Props {
  kind: LpKind;
}

const LABEL: Record<LpKind, string> = {
  dense: `标准 8 层：${LP_T} 个 token 各过 8 个不同的层，层计算 ${layerCount('dense')} 次，KV 存 ${kvEntries('dense')} 份`,
  loop: `循环：前段 1 层、${LP_BLOCK} 层的循环块走 ${LP_R} 遍、后段 1 层，只有 ${uniqueLayers('loop')} 个独立的层，每个 token 仍过 8 层，KV 每一遍各存一份，共 ${kvEntries('loop')} 份`,
  mor: `MoR：同样 ${uniqueLayers('mor')} 个独立的层，router 每一遍只留下打分最高的 6、4、2 个 token，每个 token 过 4 到 8 层，层计算 ${layerCount('mor')} 次，KV 只为走到这一遍的 token 存，共 ${kvEntries('mor')} 份`,
};

/** 每一类格子画在自己的 g 里；能联动的写上 data-hl */
const GROUPS: { cell: LpCell; hl?: string }[] = [
  { cell: 'layer' },
  { cell: 'pre' },
  { cell: 'post' },
  { cell: 'shared', hl: 'shared' },
  { cell: 'exit', hl: 'exit' },
];

/**
 * looped-transformers 页 Compare 面板（静态）：列是 6 个 token，行是从上往下走的 8 层，最上面一行是每个 token 过几层。
 * 紫色是独立的层，主色是循环块（同一组权重，每一遍都用它），灰色虚线是 MoR 里 token 退出以后跳过的遍。
 * 联动 key：shared（循环块的格子 ↔ looped_transformers.py 里调用循环块的一行）；exit（跳过的格子 ↔ 没选中的 token 状态不变的一行）；
 * route（MoR 每个 token 过几层的那一行和读数 ↔ router 挑 token 的一行）；kv（三个面板「KV 存几份」那一行 ↔ 维度表的 KV 一列）。
 */
export default function LoopDepthPanel({ kind }: Props) {
  const cells = Array.from({ length: LP_ROWS * LP_T }, (_, n) => ({ r: Math.floor(n / LP_T), t: n % LP_T }));
  const layers = tokenLayers(kind);
  const passes = kind === 'dense' ? [] : Array.from({ length: LP_R }, (_, s) => s + 1);
  return (
    <div className="lpx" data-lpx={kind}>
      <Board width={LP.W} height={LP.H} label={LABEL[kind]} framed={false}>
        <g className="lpx__head" data-hl={kind === 'mor' ? 'route' : undefined}>
          <text x={LP.X0 - 4} y={LP.HEAD_Y} textAnchor="end">
            层数
          </text>
          {layers.map((n, t) => (
            <text key={t} x={lpX(t) + LP.CW / 2} y={LP.HEAD_Y} textAnchor="middle">
              {String(n)}
            </text>
          ))}
        </g>
        {Array.from({ length: LP_ROWS }, (_, r) => (
          <text key={r} className="lpx__rowlabel" x={LP.X0 - 4} y={lpY(r) + LP.CH - 2.5} textAnchor="end">
            {rowLabel(kind, r)}
          </text>
        ))}
        {GROUPS.map(({ cell, hl }) => {
          const own = cells.filter((c) => cellOf(kind, c.r, c.t) === cell);
          if (own.length === 0) return null;
          return (
            <g key={cell} className={`lpx__g lpx__g--${cell}`} data-hl={hl}>
              {own.map((c) => (
                <rect key={`${c.r}-${c.t}`} className={`lpx__cell lpx__cell--${cell}`} data-r={c.r} data-t={c.t} x={lpX(c.t)} y={lpY(c.r)} width={LP.CW} height={LP.CH} />
              ))}
            </g>
          );
        })}
        {passes.map((s) => {
          const y1 = lpY(1 + (s - 1) * LP_BLOCK);
          const y2 = lpY(s * LP_BLOCK) + LP.CH;
          return (
            <g key={s} className="lpx__pass">
              <path d={`M${LP.BR_X} ${y1}h3V${y2}h-3`} />
              <text x={LP.BR_X + 6} y={(y1 + y2) / 2 + 3}>{`第 ${s} 遍`}</text>
            </g>
          );
        })}
      </Board>
      <div className="lpx__read mono">
        <p className="lpx__row">
          {'独立的层 '}
          <b data-v="unique">{String(uniqueLayers(kind))}</b>
        </p>
        {kind === 'mor' ? (
          <p className="lpx__row" data-v="depth" data-hl="route">
            {'每个 token 过 '}
            <b>{String(Math.min(...layers))}</b>
            {' 到 '}
            <b>{String(Math.max(...layers))}</b>
            {' 层'}
          </p>
        ) : (
          <p className="lpx__row" data-v="depth">
            {'每个 token 过 '}
            <b>{String(layers[0])}</b>
            {' 层'}
          </p>
        )}
        <p className="lpx__row">
          {'层计算 '}
          <b data-v="compute">{String(layerCount(kind))}</b>
          {' 次'}
        </p>
        <p className="lpx__row" data-hl="kv">
          {'KV 存 '}
          <b data-v="kv">{String(kvEntries(kind))}</b>
          {' 份'}
        </p>
      </div>
    </div>
  );
}
