import { clockX, handTip, RC, ropeDot, ropeTheta, ropeWavelength } from '../../lib/rope';
import { Arrow } from './primitives/Arrow';
import { Board } from './primitives/Board';

/** 示意用的玩具设定：d = 8（4 对维度）、base = 10⁴，θ 依次是 1、0.1、0.01、0.001 */
export const TOY = { d: 8, base: 10000 } as const;
const PAIRS = TOY.d / 2;
/** q 和 k 的每一对都从 (1, 0) 出发，RoPE 之后 q·k = Σ cos((m − n)·θ_i) */
const UNIT = Array.from({ length: TOY.d }, (_, j) => (j % 2 === 0 ? 1 : 0));

const fmt = (x: number) => (x >= 100 ? String(Math.round(x)) : String(Number(x.toPrecision(2))));

interface Props {
  /** query 的位置 */
  m: number;
  /** key 的位置 */
  n: number;
}

/**
 * RoPE 的旋转示意：每对维度一个钟面，指针是这一对的二维向量。
 * q（主色）转 m·θ_i，k（警示色）转 n·θ_i，两根指针的夹角 (m − n)·θ_i 决定这一对对 q·k 的贡献。
 * 联动 key：freq（每对的频率 θ_i）、rot（旋转后的指针）。
 */
export default function RopeClocks({ m, n }: Props) {
  const dot = ropeDot(UNIT, UNIT, m, n, TOY.base);
  return (
    <div className="ropec" data-m={m} data-n={n}>
      <Board width={RC.W} height={RC.H} label={`RoPE：query 在位置 ${m}、key 在位置 ${n}，4 对维度各按自己的频率旋转`}>
        {Array.from({ length: PAIRS }, (_, i) => {
          const cx = clockX(i, PAIRS);
          const theta = ropeTheta(i, TOY.d, TOY.base);
          const q = handTip(cx, m * theta);
          const k = handTip(cx, n * theta);
          return (
            <g key={i} className="ropec__clock" data-pair={i}>
              <circle className="ropec__dial" cx={cx} cy={RC.CY} r={RC.R} />
              <line className="ropec__axis" x1={cx} y1={RC.CY} x2={cx + RC.R} y2={RC.CY} />
              <g className="ropec__hand ropec__hand--k" data-angle={Number((n * theta).toFixed(4))}>
                <Arrow x1={cx} y1={RC.CY} x2={k.x} y2={k.y} tone="warn" hl="rot" />
              </g>
              <g className="ropec__hand ropec__hand--q" data-angle={Number((m * theta).toFixed(4))}>
                <Arrow x1={cx} y1={RC.CY} x2={q.x} y2={q.y} tone="accent" hl="rot" />
              </g>
              <circle className="ropec__hub" cx={cx} cy={RC.CY} r={2.5} />
              <text className="ropec__freq" x={cx} y={RC.LY1} textAnchor="middle" data-hl="freq">
                θ{String.fromCharCode(0x2080 + i)} = {fmt(theta)}
              </text>
              <text className="ropec__wave" x={cx} y={RC.LY2} textAnchor="middle">
                λ ≈ {fmt(ropeWavelength(i, TOY.d, TOY.base))}
              </text>
            </g>
          );
        })}
      </Board>
      <p className="ropec__read mono">
        <span className="ropec__key">
          <i className="cmp__sw cmp__sw--round viz-tone-accent" />q：位置 m = {m}
        </span>
        <span className="ropec__key">
          <i className="cmp__sw cmp__sw--round viz-tone-warn" />k：位置 n = {n}
        </span>
        <span data-ropec="delta">m − n = {m - n}</span>
        <span data-ropec="dot">
          q·k = <b>{dot.toFixed(3)}</b>
        </span>
      </p>
    </div>
  );
}
