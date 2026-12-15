import { toneClass, type Tone } from './tone';

interface Props {
  /** 按行给出的格子值，取值 [0, 1]（例如 attention 权重：行是 query，列是 key）；null 表示被 mask 掉的格子 */
  values: (number | null)[][];
  /** 左上角 */
  x: number;
  y: number;
  /** 格子边长 */
  cell: number;
  /** 格子之间的空隙 */
  gap?: number;
  /** 填充色；颜色深浅（fill-opacity）就是格子的值 */
  tone?: Tone;
  /** 普通格子的联动 key */
  hl?: string;
  /** 被 mask 的格子的联动 key */
  maskHl?: string;
  /** 用框标出的一列（例如 attention sink 所在的第 0 列） */
  focusCol?: number;
  /** 这个框的联动 key */
  focusHl?: string;
  /** 每行左边的标签（右对齐），例如 query 的位置 */
  rowLabels?: string[];
  /** 每列上方的标签，例如 key 的位置 */
  colLabels?: string[];
}

const r3 = (v: number) => Number(v.toFixed(3));

/**
 * 热力图图元：attention 矩阵、混合矩阵这类「每格一个 0–1 的数」的图。
 * 普通格子 rect.viz-heat__cell（data-i、data-j、data-w = 值，保留 3 位小数）；
 * 被 mask 的格子 rect.viz-heat__cell--masked（虚线框、不填色，没有 data-w）；focusCol 画一个 rect.viz-heat__focus。
 * 格子里不写字：值靠颜色深浅表示，需要读数时在图外另写。
 */
export function Heatmap({ values, x, y, cell, gap = 1, tone = 'accent', hl, maskHl, focusCol, focusHl, rowLabels, colLabels }: Props) {
  const step = cell + gap;
  const rows = values.length;
  const cols = Math.max(0, ...values.map((r) => r.length));
  for (const r of values) for (const v of r) if (v !== null && !(v >= 0 && v <= 1)) throw new Error(`Heatmap: values must be in [0, 1] or null, got ${v}`);
  if (focusCol !== undefined && !(Number.isInteger(focusCol) && focusCol >= 0 && focusCol < cols)) {
    throw new Error(`Heatmap: focusCol must be a column index in [0, ${cols - 1}], got ${focusCol}`);
  }
  return (
    <g className={`viz-heat ${toneClass(tone)}`}>
      {rowLabels?.map((l, i) => (
        <text key={`r${i}`} className="viz-heat__label" x={x - 4} y={y + i * step + cell / 2} textAnchor="end" dominantBaseline="central">
          {l}
        </text>
      ))}
      {colLabels?.map((l, j) => (
        <text key={`c${j}`} className="viz-heat__label" x={x + j * step + cell / 2} y={y - 4} textAnchor="middle">
          {l}
        </text>
      ))}
      {values.flatMap((row, i) =>
        row.map((v, j) =>
          v === null ? (
            <rect key={`${i}-${j}`} className="viz-heat__cell viz-heat__cell--masked" data-i={i} data-j={j} x={x + j * step} y={y + i * step} width={cell} height={cell} data-hl={maskHl} />
          ) : (
            <rect key={`${i}-${j}`} className="viz-heat__cell" data-i={i} data-j={j} data-w={r3(v)} x={x + j * step} y={y + i * step} width={cell} height={cell} fillOpacity={r3(v)} data-hl={hl} />
          ),
        ),
      )}
      {focusCol !== undefined && (
        <rect className="viz-heat__focus" x={x + focusCol * step - 2} y={y - 2} width={cell + 4} height={rows * step - gap + 4} rx={3} data-hl={focusHl} />
      )}
    </g>
  );
}
