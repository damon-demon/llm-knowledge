import { toneClass, type Tone } from './tone';

interface Props {
  x: number;
  y: number;
  w: number;
  h: number;
  tone?: Tone;
  /** 联动高亮的 key，写到 data-hl 上 */
  hl?: string;
  /** 方块里居中显示的文字 */
  label?: string;
  /** 竖向等分成几格（例如显存切成 N 份） */
  cells?: number;
  dashed?: boolean;
  className?: string;
}

/** 张量方块 / 带文字的节点框 */
export function Block({ x, y, w, h, tone = 'muted', hl, label, cells = 1, dashed = false, className }: Props) {
  const dividers = Array.from({ length: Math.max(0, cells - 1) }, (_, i) => x + (w * (i + 1)) / cells);
  return (
    <g className={['viz-block', toneClass(tone), className].filter(Boolean).join(' ')} data-hl={hl}>
      <rect className="viz-block__rect" x={x} y={y} width={w} height={h} rx={2} strokeDasharray={dashed ? '4 3' : undefined} />
      {dividers.map((dx) => (
        <line key={dx} className="viz-block__cell" x1={dx} y1={y} x2={dx} y2={y + h} />
      ))}
      {label && (
        <text className="viz-block__label" x={x + w / 2} y={y + h / 2} textAnchor="middle" dominantBaseline="central">
          {label}
        </text>
      )}
    </g>
  );
}
