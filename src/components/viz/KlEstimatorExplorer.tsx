import { curvePath, dotRadius, KC, KC_H, kcX, kcY, KL_FN, KL_KEYS, KL_P, klFmt, klStats, logRatios } from '../../lib/kl-estimators';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const X_TICKS = [-2, -1, 0, 1, 2];
const Y_TICKS = [-2, 0, 2, 4];
const NAME = { k1: 'k1 = −x', k2: 'k2 = x²/2', k3: 'k3 = eˣ − x − 1' } as const;
const LEGEND_X = [KC.X0, KC.X0 + 74, KC.X0 + 152];
const LEGEND_Y = 13;

interface Props {
  /** π_ref 偏离 π_θ 的程度：π_ref(i) ∝ π_θ(i)·exp(s·d_i) */
  s: number;
}

/**
 * 三条曲线是 k1、k2、k3 随 x = log(π_ref/π_θ) 的变化；每条曲线上 4 个点是玩具分布的 4 个 token（点越大，π_θ 的概率越高），
 * 水平虚线是真实的 KL[π_θ‖π_ref]，最上面一行是图例。下面的读数按 π_θ 精确求期望。
 * 联动 key：k1、k2、k3（曲线、曲线上的点、读数的一行 ↔ kl_estimators.py 里对应的一行）。
 */
export function KlCurves({ s }: Props) {
  const xs = logRatios(s);
  const st = klStats(s);
  const zeroY = kcY(0);
  const zeroX = kcX(0);
  const base = KC.TOP + KC.PLOT_H;
  return (
    <div className="klx" data-s={s.toFixed(1)}>
      <Board width={KC.W} height={KC_H} label={`s = ${s.toFixed(1)} 时 k1、k2、k3 三个 KL 估计量在 4 个 token 上的取值，真实的 KL 是 ${klFmt(st.kl)}`}>
        <line className="klx__axis" x1={KC.X0} y1={zeroY} x2={KC.X1} y2={zeroY} />
        <line className="klx__axis" x1={zeroX} y1={KC.TOP} x2={zeroX} y2={base} />
        <line className="klx__kl" x1={KC.X0} y1={kcY(st.kl)} x2={KC.X1} y2={kcY(st.kl)} />
        {KL_KEYS.map((k, j) => (
          <g key={k} className={`klx__est klx__est--${k}`} data-hl={k}>
            <path className="klx__curve" d={curvePath(k)} />
            {xs.map((x, i) => (
              <circle key={i} className="klx__dot" data-i={i} cx={kcX(x)} cy={kcY(KL_FN[k](x))} r={dotRadius(KL_P[i])} />
            ))}
            <line className="klx__curve" x1={LEGEND_X[j]} y1={LEGEND_Y - 3} x2={LEGEND_X[j] + 14} y2={LEGEND_Y - 3} />
            <text className="klx__name" x={LEGEND_X[j] + 18} y={LEGEND_Y}>
              {NAME[k]}
            </text>
          </g>
        ))}
        {X_TICKS.map((t) => (
          <text key={t} className="klx__tick" x={kcX(t)} y={base + 12} textAnchor="middle">
            {klFmt(t, 0)}
          </text>
        ))}
        {Y_TICKS.filter((t) => t !== 0).map((t) => (
          <text key={t} className="klx__tick" x={KC.X0 - 4} y={kcY(t) + 3} textAnchor="end">
            {klFmt(t, 0)}
          </text>
        ))}
        <text className="klx__tick" x={KC.X1} y={base + 23} textAnchor="end">
          x = log(π_ref / π_θ)
        </text>
      </Board>
      <div className="klx__read mono">
        <p data-klx="kl">
          {`s = ${klFmt(s, 1)} · KL[π_θ‖π_ref] = `}<b data-v="kl">{klFmt(st.kl)}</b>{' · 反方向 KL[π_ref‖π_θ] = '}<b data-v="fkl">{klFmt(st.fkl)}</b>
        </p>
        {KL_KEYS.map((k) => (
          <p key={k} className="klx__row" data-klx={k} data-hl={k}>
            {`${k}：均值 `}<b data-v={`${k}-mean`}>{klFmt(st.est[k].mean)}</b>{' · 偏差 '}<b data-v={`${k}-bias`}>{klFmt(st.est[k].bias, 3, true)}</b>{' · 标准差 '}<b data-v={`${k}-std`}>{klFmt(st.est[k].std)}</b>
          </p>
        ))}
      </div>
    </div>
  );
}

/** 拖动 s，看三个估计量的偏差和方差怎么变（kl-estimators 页「图示」） */
export default function KlEstimatorExplorer() {
  return (
    <Explorable
      label="三个 KL 估计量：拖动 π_ref 偏离 π_θ 的程度 s，看均值、偏差和标准差"
      params={[{ key: 's', label: 'π_ref 偏离的程度 s', min: -15, max: 20, initial: 10, format: (v) => klFmt(v / 10, 1) }]}
    >
      {({ s }) => (
        <>
          <KlCurves s={s / 10} />
          <p className="klx__note">
            玩具分布：π_θ 有 4 个 token，概率是 0.4、0.3、0.2、0.1；π_ref(i) ∝ π_θ(i)·exp(s·d_i)，d = (−1, −0.5, 0.5, 1)，s = 0 时两个分布相同。token 从 π_θ 采样，x = log(π_ref/π_θ)；水平虚线是真实的 KL[π_θ‖π_ref]，点越大，π_θ 给这个 token 的概率越高。均值和标准差按 π_θ 精确求期望，标准差是单个样本的。
          </p>
        </>
      )}
    </Explorable>
  );
}
