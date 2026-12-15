import { ND, ND_AXIS, ND_H, ND_OUT, ND_PROBE, ndBar, ndBase, ndDemo, ndFmt, ndY } from '../../lib/norm-dyt-demo';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const ROWS = [
  { key: 'x', name: '输入 x', hl: undefined },
  { key: 'ln', name: 'LayerNorm', hl: 'mean' },
  { key: 'rms', name: 'RMSNorm', hl: 'rms' },
  { key: 'dyt', name: 'DyT', hl: 'tanh' },
] as const;

interface Props {
  /** 第 6 个数（离群值）的大小 */
  outlier: number;
  /** DyT 的 α */
  alpha: number;
}

/**
 * 同一个 8 维向量（第 6 个数是离群值）过 LayerNorm、RMSNorm 和 DyT：四排柱子共用一个纵轴比例尺。
 * 输入那一排画出均值 μ 和均方根 RMS 两条虚线。
 * 联动 key：mean（μ 线和 LayerNorm 那一排）、rms（RMS 线和 RMSNorm 那一排）、tanh（DyT 那一排）。
 */
export function NormDytBars({ outlier, alpha }: Props) {
  const d = ndDemo(outlier, alpha);
  const values = { x: d.x, ln: d.ln, rms: d.rms, dyt: d.dyt };
  const { mean, sigma, rms } = d.stats;
  const a = alpha.toFixed(1);
  const stat = (key: 'mean' | 'rms', v: number, name: string, below: boolean) => {
    const y = ndY(v, 0);
    return (
      <g className={`ndx__stat ndx__stat--${key}`} data-hl={key}>
        <line x1={ND_AXIS.x1} y1={y} x2={ND_AXIS.x2} y2={y} />
        <text x={ND_AXIS.label} y={below ? y + 8 : y - 2}>
          {name}
        </text>
      </g>
    );
  };
  return (
    <div className="ndx" data-out={outlier} data-alpha={a}>
      <Board width={ND.W} height={ND_H} label={`离群值为 ${outlier}、α = ${a} 时，同一个 8 维向量经过 LayerNorm、RMSNorm 和 DyT 的输出`}>
        {ROWS.map((row, r) => (
          <g key={row.key} className={`ndx__row ndx__row--${row.key}`}>
            <text className="ndx__name" x={ND.X0 - 8} y={ndBase(r) - (ND.UP * ND.U) / 2} textAnchor="end" dominantBaseline="central">
              {row.name}
            </text>
            <line className="ndx__axis" x1={ND_AXIS.x1} y1={ndBase(r)} x2={ND_AXIS.x2} y2={ndBase(r)} />
            {values[row.key].map((v, j) => {
              const b = ndBar(v, r);
              return (
                <rect
                  key={j}
                  className={j === ND_OUT ? 'ndx__bar ndx__bar--out' : 'ndx__bar'}
                  data-j={j}
                  data-val={Number(v.toFixed(3))}
                  x={ND.X0 + j * ND.STEP}
                  y={b.y}
                  width={ND.BAR}
                  height={b.h}
                  data-hl={row.hl}
                />
              );
            })}
          </g>
        ))}
        {d.x[ND_OUT] > ND.UP && (
          <text className="ndx__clip" x={ND.X0 + ND_OUT * ND.STEP + ND.BAR / 2} y={ndBase(0) - ND.UP * ND.U - 3} textAnchor="middle">
            {outlier}
          </text>
        )}
        {stat('rms', rms, 'RMS', false)}
        {stat('mean', mean, 'μ', true)}
        <line className="ndx__bound" x1={ND_AXIS.x1} y1={ndY(1, 3)} x2={ND_AXIS.x2} y2={ndY(1, 3)} />
        <text className="ndx__tick" x={ND_AXIS.label} y={ndY(1, 3)} dominantBaseline="central">
          1
        </text>
      </Board>
      <div className="ndx__read mono">
        <p data-ndx="ln">
          LayerNorm：μ = <b data-v="mean">{ndFmt(mean)}</b> · σ = <b data-v="sigma">{ndFmt(sigma)}</b> · 0.9 → <b data-v="probe">{ndFmt(d.ln[ND_PROBE])}</b> · 离群值 → <b data-v="out">{ndFmt(d.ln[ND_OUT])}</b>
        </p>
        <p data-ndx="rms">
          RMSNorm：RMS = <b data-v="rms">{ndFmt(rms)}</b> · 0.9 → <b data-v="probe">{ndFmt(d.rms[ND_PROBE])}</b> · 离群值 → <b data-v="out">{ndFmt(d.rms[ND_OUT])}</b>
        </p>
        <p data-ndx="dyt">
          DyT：α = <b data-v="alpha">{a}</b> · 0.9 → <b data-v="probe">{ndFmt(d.dyt[ND_PROBE])}</b> · 离群值 → <b data-v="out">{ndFmt(d.dyt[ND_OUT])}</b>
        </p>
      </div>
    </div>
  );
}

/** 拖动离群值和 DyT 的 α，比较三种 norm 怎么处理同一个向量（rmsnorm-dyt 页「图示」） */
export default function NormDytExplorer() {
  return (
    <Explorable
      label="LayerNorm、RMSNorm 和 DyT：拖动离群值的大小和 DyT 的 α，比较三种 norm 对同一个向量的输出"
      params={[
        { key: 'out', label: '离群值', min: 1, max: 8, initial: 6 },
        { key: 'a', label: 'DyT 的 α', min: 1, max: 20, initial: 10, format: (v) => (v / 10).toFixed(1) },
      ]}
    >
      {({ out, a }) => (
        <>
          <NormDytBars outlier={out} alpha={a / 10} />
          <p className="ndx__note">
            玩具设定：一个 token 的 8 维特征，第 6 个数是离群值，其余 7 个数固定；γ = 1、β = 0，不带 ε。四排共用一个纵轴比例尺，输入的离群值超过 3 的部分截掉了，上方写着它的值。读数里的 0.9 是第 3 个数。
          </p>
        </>
      )}
    </Explorable>
  );
}
