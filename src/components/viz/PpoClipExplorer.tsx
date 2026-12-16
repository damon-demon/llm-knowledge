import { clipObjective, clipSlope, DUAL_C, flatZones, gaeWeights, objectivePath, PC, PC_H, pcFmt, pcX, pcY, rawPath } from '../../lib/ppo-clip';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const TICKS = [0, 1, 2, 3];
const BAR_TICKS = [0, 5, 10, 15];
const STATE = { clip: '被 clip，梯度为 0', dual: '被 dual-clip，梯度为 0', free: '没被 clip' } as const;

interface Props {
  /** 优势 A 的符号：1 或 −1 */
  sign: number;
  /** clip 范围 ε */
  eps: number;
  /** 新旧策略的概率比 ρ */
  rho: number;
  /** GAE 的 λ（γ = 1） */
  lam: number;
}

/**
 * 上图：PPO 的 clip 目标随 ρ 的变化，虚线是不 clip 的 ρA，阴影是梯度为 0 的区间；A < 0 时加上 dual-clip 的下界 c·A。
 * 下图：GAE 里往后第 l 步的 δ 的权重 λ^l。
 * 联动 key：clip（ε 截断的阴影）、dual（dual-clip 的阴影和下界线）、lam（GAE 的权重柱）。
 */
export function PpoClipPlots({ sign, eps, rho, lam }: Props) {
  const adv = sign > 0 ? 1 : -1;
  const dual = adv < 0 ? DUAL_C : undefined;
  const obj = clipObjective(rho, adv, eps, dual);
  const slope = clipSlope(rho, adv, eps, dual);
  const state = slope !== 0 ? STATE.free : dual !== undefined && rho > dual ? STATE.dual : STATE.clip;
  const weights = gaeWeights(lam, PC.BARS);
  const zero = pcY(0, adv);
  const tickY = PC.TOP + PC.PLOT_H + 11;
  const barBase = PC.GAE_TOP + PC.BAR_H;
  const name = adv > 0 ? 'A > 0' : 'A < 0';
  return (
    <div className="pcx" data-sign={adv} data-eps={eps.toFixed(1)} data-rho={rho.toFixed(1)} data-lam={lam.toFixed(2)}>
      <Board width={PC.W} height={PC_H} label={`${name}、ε = ${eps.toFixed(1)}、ρ = ${rho.toFixed(1)} 时 PPO 的 clip 目标，以及 λ = ${lam.toFixed(2)} 时 GAE 各步的权重`}>
        {flatZones(adv, eps, dual).map((z) => (
          <rect
            key={z.kind}
            className={`pcx__zone pcx__zone--${z.kind}`}
            data-hl={z.kind}
            x={pcX(z.from)}
            y={PC.TOP}
            width={Number((pcX(z.to) - pcX(z.from)).toFixed(2))}
            height={PC.PLOT_H}
          />
        ))}
        <line className="pcx__axis" x1={PC.X0} y1={zero} x2={PC.X1} y2={zero} />
        {[1 - eps, 1 + eps].map((x) => (
          <line key={x} className="pcx__eps" x1={pcX(x)} y1={PC.TOP} x2={pcX(x)} y2={PC.TOP + PC.PLOT_H} />
        ))}
        {dual !== undefined && (
          <g className="pcx__dual" data-hl="dual">
            <line x1={PC.X0} y1={pcY(dual * adv, adv)} x2={PC.X1} y2={pcY(dual * adv, adv)} />
            <text x={PC.X0 + 4} y={pcY(dual * adv, adv) - 4}>
              {`c·A，c = ${dual}`}
            </text>
          </g>
        )}
        <path className="pcx__raw" d={rawPath(adv)} />
        <path className="pcx__obj" d={objectivePath(adv, eps, dual)} />
        <circle className="pcx__dot" cx={pcX(rho)} cy={pcY(obj, adv)} r={4} />
        {TICKS.map((t) => (
          <text key={t} className="pcx__tick" x={pcX(t)} y={tickY} textAnchor="middle">
            {t}
          </text>
        ))}
        <text className="pcx__tick" x={PC.X1} y={tickY} textAnchor="end">
          ρ
        </text>
        <text className="pcx__title" x={PC.X0} y={PC.TOP - 5}>
          {`clip 目标（${name}）`}
        </text>
        <text className="pcx__title" x={PC.X0} y={PC.GAE_TOP - 6}>
          GAE：往后第 l 步的 δ 乘上 λ^l
        </text>
        {weights.map((w, l) => {
          const h = Number((w * PC.BAR_H).toFixed(2));
          return (
            <rect
              key={l}
              className="pcx__w"
              data-hl="lam"
              data-l={l}
              data-w={Number(w.toFixed(3))}
              x={PC.X0 + l * PC.BAR_STEP}
              y={Number((barBase - h).toFixed(2))}
              width={PC.BAR_W}
              height={h}
            />
          );
        })}
        <line className="pcx__axis" x1={PC.X0 - 2} y1={barBase} x2={PC.X0 + (PC.BARS - 1) * PC.BAR_STEP + PC.BAR_W + 2} y2={barBase} />
        {BAR_TICKS.map((l) => (
          <text key={l} className="pcx__tick" x={PC.X0 + l * PC.BAR_STEP + PC.BAR_W / 2} y={barBase + 11} textAnchor="middle">
            {l}
          </text>
        ))}
      </Board>
      <div className="pcx__read mono">
        <p data-pcx="clip">
          {`${name} · ρ = `}<b data-v="rho">{pcFmt(rho)}</b> · 目标 = <b data-v="obj">{pcFmt(obj)}</b> · 对 ρ 的梯度 <b data-v="slope">{pcFmt(slope)}</b>（<span data-v="state">{state}</span>）
        </p>
        <p data-pcx="gae">
          λ = <b data-v="lam">{lam.toFixed(2)}</b> · 第 10 步的权重 <b data-v="w10">{pcFmt(weights[10])}</b> · 权重之和 1/(1 − λ) = <b data-v="sum">{lam < 1 ? (1 / (1 - lam)).toFixed(1) : '∞'}</b>
        </p>
      </div>
    </div>
  );
}

/** 拖动 ρ、ε，切换优势的符号，看 clip 在哪一侧截断梯度；拖动 λ，看 GAE 的权重怎么衰减（ppo-clip-gae 页「图示」） */
export default function PpoClipExplorer() {
  return (
    <Explorable
      label="PPO 的 clip 目标和 GAE 的权重：切换优势的符号，拖动 ε、概率比 ρ 和 λ"
      params={[
        { key: 'a', label: '优势的符号', min: -1, max: 1, step: 2, initial: 1, format: (v) => (v > 0 ? 'A > 0' : 'A < 0') },
        { key: 'e', label: 'clip 范围 ε', min: 1, max: 4, initial: 2, format: (v) => (v / 10).toFixed(1) },
        { key: 'r', label: '概率比 ρ', min: 1, max: 35, initial: 15, format: (v) => (v / 10).toFixed(1) },
        { key: 'l', label: 'GAE 的 λ', min: 0, max: 20, initial: 19, format: (v) => (v / 20).toFixed(2) },
      ]}
    >
      {({ a, e, r, l }) => (
        <>
          <PpoClipPlots sign={a} eps={e / 10} rho={r / 10} lam={l / 20} />
          <p className="pcx__note">
            上图：横轴是新旧策略在这个 token 上的概率比 ρ，实线是 clip 目标 min(ρA, clip(ρ, 1 − ε, 1 + ε)·A)，A 取 +1 或 −1；虚线是不 clip 的 ρA，两条竖虚线是 1 − ε 和 1 + ε，阴影是梯度为 0 的区间。A &lt; 0 时多一条 dual-clip 的下界 c·A（c = 3），实线再和它取 max，ρ &gt; 3 后变平。下图：GAE 把往后第 l 步的 δ 乘上 (γλ)^l 再相加，这里 γ = 1，只画前 16 步。
          </p>
        </>
      )}
    </Explorable>
  );
}
