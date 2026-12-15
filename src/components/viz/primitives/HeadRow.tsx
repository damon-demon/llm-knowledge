import { spread } from '../../../lib/viz-layout';
import { toneClass, type Tone } from './tone';

interface Props {
  /** head 个数 */
  n: number;
  /** 这一行占据的横向区间 [x, x + width]，head 均匀分布 */
  x: number;
  width: number;
  y: number;
  r?: number;
  tone?: Tone;
  hl?: string;
}

/** 一行 head（圆点） */
export function HeadRow({ n, x, width, y, r = 6, tone = 'accent', hl }: Props) {
  return (
    <g className="viz-heads">
      {spread(n, x, x + width).map((cx, i) => (
        <circle key={i} className={`viz-head ${toneClass(tone)}`} cx={cx} cy={y} r={r} data-hl={hl} />
      ))}
    </g>
  );
}
