import { arrowHead } from '../../../lib/viz-layout';
import { toneClass, type Tone } from './tone';

interface Props {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  tone?: Tone;
  hl?: string;
  /** false 时只画连线、不画箭头 */
  head?: boolean;
  dashed?: boolean;
  /** 线段中点上方的文字 */
  label?: string;
}

/** 箭头 / 连线 */
export function Arrow({ x1, y1, x2, y2, tone = 'muted', hl, head = true, dashed = false, label }: Props) {
  const tip = head ? arrowHead(x1, y1, x2, y2) : null;
  const end = tip ? tip.base : { x: x2, y: y2 };
  return (
    <g className={`viz-arrow ${toneClass(tone)}`} data-hl={hl}>
      <line className="viz-arrow__line" x1={x1} y1={y1} x2={end.x} y2={end.y} strokeDasharray={dashed ? '3 2' : undefined} />
      {tip && <polygon className="viz-arrow__head" points={tip.points} />}
      {label && (
        <text className="viz-arrow__label" x={(x1 + x2) / 2} y={(y1 + y2) / 2 - 4} textAnchor="middle">
          {label}
        </text>
      )}
    </g>
  );
}
