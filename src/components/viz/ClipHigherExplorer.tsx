import { CH, CH_SYM, chFmt, chX, chY, clipBounds, lowerPath, upperPath, wedgePoints } from '../../lib/clip-higher';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const TICKS = [0, 0.5, 1];

interface Props {
  p: number;
  epsLow: number;
  epsHigh: number;
}

/**
 * 横轴 p_old，纵轴 p_new。阴影是 A > 0 和 A < 0 都还有梯度的范围：上边是 A > 0 的上界 min(1, (1 + ε_high)·p_old)，
 * 下边是 A < 0 的下界 (1 − ε_low)·p_old；虚线是对称 ε = 0.2 的上界，点线是 p_new = p_old。竖线标出当前的 p_old。
 * 联动 key：high、low（边界线和它上面的点、读数的一行 ↔ entropy_collapse.py 里 clip_bounds 对应的一行）。
 */
export function ClipWedge({ p, epsLow, epsHigh }: Props) {
  const b = clipBounds(p, epsLow, epsHigh);
  const x = chX(p);
  return (
    <div className="chx" data-p={p.toFixed(2)}>
      <Board width={CH.W} height={CH.H} label={`p_old = ${p.toFixed(2)}，ε_low = ${epsLow.toFixed(2)}，ε_high = ${epsHigh.toFixed(2)}：A > 0 时 p_new 的上界 ${chFmt(b.up)}，A < 0 时的下界 ${chFmt(b.down)}`}>
        <polygon className="chx__wedge" points={wedgePoints(epsLow, epsHigh)} />
        <line className="chx__axis" x1={CH.X0} y1={CH.Y0} x2={CH.X1} y2={CH.Y0} />
        <line className="chx__axis" x1={CH.X0} y1={CH.Y0} x2={CH.X0} y2={CH.Y1} />
        <line className="chx__diag" x1={chX(0)} y1={chY(0)} x2={chX(1)} y2={chY(1)} />
        <path className="chx__sym" d={upperPath(CH_SYM)} />
        <line className="chx__now" x1={x} y1={CH.Y0} x2={x} y2={CH.Y1} />
        <g className="chx__bound chx__bound--high" data-hl="high">
          <path className="chx__line" d={upperPath(epsHigh)} />
          <circle className="chx__dot" cx={x} cy={chY(Math.min(1, b.up))} r={3.5} />
        </g>
        <g className="chx__bound chx__bound--low" data-hl="low">
          <path className="chx__line" d={lowerPath(epsLow)} />
          <circle className="chx__dot" cx={x} cy={chY(b.down)} r={3.5} />
        </g>
        {TICKS.map((t) => (
          <g key={t}>
            <text className="chx__tick" x={chX(t)} y={CH.Y0 + 12} textAnchor="middle">
              {t}
            </text>
            <text className="chx__tick" x={CH.X0 - 5} y={chY(t) + 3} textAnchor="end">
              {t}
            </text>
          </g>
        ))}
        <text className="chx__tick" x={CH.X1} y={CH.Y0 + 24} textAnchor="end">
          p_old
        </text>
        <text className="chx__tick" x={CH.X0} y={CH.Y1 - 10} textAnchor="middle">
          p_new
        </text>
      </Board>
      <div className="chx__read mono">
        <p className="chx__row" data-chx="high" data-hl="high">
          {'A > 0：上界 (1 + ε_high)·p_old = '}<b data-v="up">{chFmt(b.up)}</b>
          {b.free ? (
            <span data-v="up-state">{'，不小于 1，等于不限'}</span>
          ) : (
            <span data-v="up-state">
              {'，只比 p_old 高 '}<b>{chFmt(b.up - p)}</b>
            </span>
          )}
        </p>
        <p className="chx__row" data-chx="low" data-hl="low">
          {'A < 0：下界 (1 − ε_low)·p_old = '}<b data-v="down">{chFmt(b.down)}</b>
        </p>
        <p data-chx="sym">
          {`对照：对称 ε = ${CH_SYM} 的上界是 `}<b data-v="sym">{chFmt(b.sym)}</b>
        </p>
      </div>
    </div>
  );
}

/** 拖动 p_old、ε_low、ε_high，看 clip 给一个 token 的新概率留了多少空间（entropy-collapse 页「图示」） */
export default function ClipHigherExplorer() {
  const fmt = (v: number) => (v / 100).toFixed(2);
  return (
    <Explorable
      label="clip-higher：拖动 p_old、ε_low 和 ε_high，看 A > 0 时 p_new 最多升到多少、A < 0 时最多降到多少"
      params={[
        { key: 'p', label: 'p_old', min: 1, max: 99, initial: 1, format: fmt },
        { key: 'lo', label: 'ε_low', min: 10, max: 40, initial: 20, format: fmt },
        { key: 'hi', label: 'ε_high', min: 10, max: 40, initial: 28, format: fmt },
      ]}
    >
      {({ p, lo, hi }) => (
        <>
          <ClipWedge p={p / 100} epsLow={lo / 100} epsHigh={hi / 100} />
          <p className="chx__note">
            clip 的是概率比 ρ = p_new / p_old：A &gt; 0 时 ρ 超过 1 + ε_high、A &lt; 0 时 ρ 低于 1 − ε_low，这个 token 就不再有梯度。阴影是 A &gt; 0 和 A &lt; 0 都还有梯度的范围：A &gt; 0 时越过上边、A &lt; 0 时越过下边，梯度为 0；反方向越出阴影时梯度照常。虚线是对称 ε = 0.2 的上界，点线是 p_new = p_old。只看这一个 token 的 clip，不考虑其他 token 的概率怎么变。
          </p>
        </>
      )}
    </Explorable>
  );
}
