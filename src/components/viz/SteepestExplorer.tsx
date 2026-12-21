import { ST_ANGLES, ST_H, ST_INIT, ST_NORMS, STX, stArgmax, stCurve, stDual, stGrad, stReadouts, stStep, stxA, stxPt, stxV } from '../../lib/steepest';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const V_TICKS: readonly (readonly [number, string])[] = [
  [1, '1'],
  [1.2, '1.2'],
  [1.4, '1.4'],
];
const A_TICKS = [0, 45, 90];
const X_TICKS: readonly (readonly [number, string])[] = [
  [-1, '−1'],
  [0, '0'],
  [1, '1'],
];
const curvePoints = (v: number[]) => v.map((y, d) => `${stxA(d)},${stxV(y)}`).join(' ');

/**
 * 左边：ℓ2 的单位球（圆）和 ℓ∞ 的单位球（正方形），梯度 g，两种范数下和 g 内积最大的方向 u（当前范数实线、另一个虚线），锐度 h = 1 时的一步 Δθ。
 * 右边：φ 从 0° 到 90° 时两种范数的对偶范数 gᵀu（ℓ2 是 1，ℓ∞ 是 cos φ + sin φ），圆点是当前的 φ。
 * 联动 key：dir（当前范数的 u 和第一行读数 ↔ lion.py 里求 u 的一行）、dual（右边当前范数的曲线和圆点、第二行读数 ↔ 求 gᵀu 的一行）、
 * step（左边的 Δθ 和第三行读数 ↔ steepest_step 的 return）。
 * 图例没有 key：梯度 g 和「另一个范数」不在任何一组里，点亮哪一组都变淡；「当前范数」讲 u 和右边的曲线（dir、dual），「一步 Δθ」讲 step，点亮的组里没有它讲的东西时变淡。
 */
export function SteepestPlot({ ai, norm }: { ai: number; norm: number }) {
  const deg = ST_ANGLES[ai];
  const g = stGrad(deg);
  const u = stArgmax(g, norm);
  const other = stArgmax(g, 1 - norm);
  const step = stStep(g, norm, ST_H);
  const rd = stReadouts(deg, norm);
  const [ox, oy] = stxPt(0, 0);
  const [gx, gy] = stxPt(g[0], g[1]);
  const [ux, uy] = stxPt(u[0], u[1]);
  const [qx, qy] = stxPt(other[0], other[1]);
  const [sx, sy] = stxPt(step[0], step[1]);
  const dx = stxA(deg);
  const dy = stxV(stDual(g, norm));
  const right = STX.RX + STX.PW;
  return (
    <div className="stx" data-angle={deg} data-norm={norm}>
      <Board
        width={STX.W}
        height={STX.H}
        label={`${rd.norm} 范数、梯度方向 φ = ${deg}°：方向 u = ${rd.u}，和 g 的夹角 ${rd.angle}，对偶范数 gᵀu = ${rd.dual}，h = 1 时一步的长度 ${rd.step}`}
      >
        <text className="stx__title" x={STX.CX - STX.BOX} y={STX.PY - 6}>
          单位球（半径 1）
        </text>
        <text className="stx__title" x={STX.RX} y={STX.PY - 6}>
          对偶范数 gᵀu
        </text>
        <rect className="stx__frame" x={STX.CX - STX.BOX} y={STX.CY - STX.BOX} width={2 * STX.BOX} height={2 * STX.BOX} />
        <line className="stx__axis" x1={STX.CX - STX.BOX} y1={oy} x2={STX.CX + STX.BOX} y2={oy} />
        <line className="stx__axis" x1={ox} y1={STX.CY - STX.BOX} x2={ox} y2={STX.CY + STX.BOX} />
        <circle className={`stx__ball${norm === 0 ? ' stx__ball--on' : ''}`} cx={ox} cy={oy} r={STX.R} />
        <rect className={`stx__ball${norm === 1 ? ' stx__ball--on' : ''}`} x={ox - STX.R} y={oy - STX.R} width={2 * STX.R} height={2 * STX.R} />
        {X_TICKS.map(([x, s]) => (
          <text key={s} className="stx__tick" x={stxPt(x, 0)[0]} y={STX.TICK_Y} textAnchor="middle">
            {s}
          </text>
        ))}
        <line className="stx__u stx__u--other" x1={ox} y1={oy} x2={qx} y2={qy} />
        <line className="stx__g" x1={ox} y1={oy} x2={gx} y2={gy} />
        <g className="stx__dir" data-hl="dir">
          <line className="stx__hitline" x1={ox} y1={oy} x2={ux} y2={uy} />
          <line className="stx__u" x1={ox} y1={oy} x2={ux} y2={uy} />
          <circle className="stx__utip" cx={ux} cy={uy} r={2.5} />
        </g>
        {/* g 的末端画在 u 的上面：ℓ2 下 u 就是 g，盖住 g 的线以后还看得见它的末端 */}
        <circle className="stx__gtip" cx={gx} cy={gy} r={2} />
        <g className="stx__step" data-hl="step">
          <line className="stx__hitline" x1={ox} y1={oy} x2={sx} y2={sy} />
          <line className="stx__stepline" x1={ox} y1={oy} x2={sx} y2={sy} />
          <circle className="stx__stepdot" cx={sx} cy={sy} r={3} />
        </g>
        <rect className="stx__frame" x={STX.RX} y={STX.PY} width={STX.PW} height={STX.PH} />
        {V_TICKS.map(([v, s]) => (
          <g key={s}>
            <line className="stx__grid" x1={STX.RX} y1={stxV(v)} x2={right} y2={stxV(v)} />
            <text className="stx__ytick" x={STX.RX - 3} y={stxV(v) + 3} textAnchor="end">
              {s}
            </text>
          </g>
        ))}
        {A_TICKS.map((d) => (
          <text key={d} className="stx__tick" x={stxA(d)} y={STX.TICK_Y} textAnchor="middle">
            {`${d}°`}
          </text>
        ))}
        <text className="stx__tick" x={STX.RX + STX.PW / 2} y={STX.TICK_Y + 11} textAnchor="middle">
          梯度方向 φ
        </text>
        <polyline className="stx__curve stx__curve--other" points={curvePoints(stCurve(1 - norm))} />
        <g className="stx__dual" data-hl="dual">
          <polyline className="stx__hitline" points={curvePoints(stCurve(norm))} />
          <polyline className="stx__curve" points={curvePoints(stCurve(norm))} />
          <circle className="stx__dot" cx={dx} cy={dy} r={3} />
        </g>
        <g className="stx__key">
          <g className="stx__pair stx__pair--g">
            <line className="stx__swatch stx__g" x1={4} y1={STX.LEGEND_Y - 3} x2={16} y2={STX.LEGEND_Y - 3} />
            <text className="stx__name" x={20} y={STX.LEGEND_Y}>
              梯度 g
            </text>
          </g>
          <g className="stx__pair stx__pair--cur">
            <line className="stx__swatch stx__u" x1={66} y1={STX.LEGEND_Y - 3} x2={78} y2={STX.LEGEND_Y - 3} />
            <text className="stx__name" x={82} y={STX.LEGEND_Y}>
              当前范数
            </text>
          </g>
          <g className="stx__pair stx__pair--other">
            <line className="stx__swatch stx__u--other" x1={136} y1={STX.LEGEND_Y - 3} x2={148} y2={STX.LEGEND_Y - 3} />
            <text className="stx__name" x={152} y={STX.LEGEND_Y}>
              另一个范数
            </text>
          </g>
          <g className="stx__pair stx__pair--step">
            <circle className="stx__swatch stx__stepdot" cx={218} cy={STX.LEGEND_Y - 3} r={3} />
            <text className="stx__name" x={224} y={STX.LEGEND_Y}>
              一步 Δθ（h = 1）
            </text>
          </g>
        </g>
      </Board>
      <div className="stx__read">
        <p className="stx__row-read" data-hl="dir">
          {'方向 u = '}
          <b data-v="u">{rd.u}</b>
          {'，‖u‖₂ = '}
          <b data-v="ulen">{rd.ulen}</b>
          {'，和 g 的夹角 '}
          <b data-v="angle">{rd.angle}</b>
        </p>
        <p className="stx__row-read" data-hl="dual">
          {`对偶范数 gᵀu = ${norm === 0 ? '‖g‖₂' : '‖g‖₁'} = `}
          <b data-v="dual">{rd.dual}</b>
        </p>
        <p className="stx__row-read" data-hl="step">
          {'h = 1 时一步 Δθ = −(gᵀu/h) u，长度 ‖Δθ‖₂ = '}
          <b data-v="step">{rd.step}</b>
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：梯度的方向 φ、范数；导出给单元测试核对 */
export const ST_PARAMS = [
  { key: 'a', label: '梯度方向 φ', min: 0, max: ST_ANGLES.length - 1, initial: ST_INIT.angle, format: (v: number) => `${ST_ANGLES[v]}°` },
  { key: 'n', label: '范数', min: 0, max: 1, initial: ST_INIT.norm, format: (v: number) => ST_NORMS[v] },
];

export default function SteepestExplorer() {
  return (
    <Explorable label="最速下降：拖动梯度的方向、切换 ℓ2 和 ℓ∞ 范数，看单位球上的方向、对偶范数和一步的长度" params={ST_PARAMS}>
      {({ a, n }) => (
        <>
          <SteepestPlot ai={a} norm={n} />
          <p className="stx__note">
            {`示意：二维的梯度 g = (cos φ, sin φ)，ℓ2 长度是 1。照 2409.20325 的命题 1，在单位球上找和 g 内积最大的方向 u（左边，ℓ2 的单位球是圆，ℓ∞ 的是正方形），gᵀu 就是 g 的对偶范数（右边，ℓ2 的是 ‖g‖₂ = 1，ℓ∞ 的是 ‖g‖₁ = cos φ + sin φ），锐度为 h 时最速下降的一步是 Δθ = −(gᵀu/h) u，图里 h = ${ST_H}。ℓ∞ 的 u 是 sign(g)（命题 2）；φ = 0° 或 90° 时 g 有一个坐标是 0，和 g 内积最大的方向是正方形的一整条边，sign 取 0，落在这条边的中点。图里的数都由这个设定精确算出。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
