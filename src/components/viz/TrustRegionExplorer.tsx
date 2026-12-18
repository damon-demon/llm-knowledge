import { TR_CLIP, TR_DELTA, TR_DIR_NAMES, TR_DIRS, TR_ETA, TR_GAMMA, TR_P0, TRX, trAt, trC, trEtaForKl, trFmt, trPaths, trX, trY, type TrDir } from '../../lib/trust-region';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  dir: TrDir;
  eta: number;
}

const BAR_LABELS = [
  ['去 s₁', '去 s₂'],
  ['r = 1', 'r = 0'],
  ['r = 2', 'r = 0'],
];
const STATE_NAMES = ['s₀（第一步）', 's₁', 's₂'];
const Y_TICKS = [-0.2, 0, 0.2, 0.4, 0.6];
const X_TICKS = [0, 0.5, 1, 1.5, 2];

/**
 * 上面是三个状态的策略：柱是走一步以后的概率，短横线是旧策略。下面是沿这个方向走 η 以后的四条曲线（都减去了 J(θ)）：
 * 真实提升（主色实线）、代理目标 L（主色虚线）、TRPO 的下界 L − C·最大 KL（灰色点线，掉到纵轴下限就不再画）、PPO 的 clip 代理（灰色实线）；竖线是当前的 η。
 * 横轴上的短竖线是平均 KL 正好等于 δ 的步长（TRPO 的一步）。
 * 联动 key：kl（KL 那一行读数 ↔ trust_region.py 里算平均 KL 的一行）、surr（代理目标的曲线和读数 ↔ 算代理目标的一行）、step（δ 的短竖线和最后一行读数 ↔ 算最大步长的一行）、
 * gain、bound、clip（各自的曲线和读数）。
 */
export function TrustRegionPlot({ dir, eta }: Props) {
  const pt = trAt(dir, eta);
  const paths = trPaths(dir);
  const C = trC();
  const etaD = trEtaForKl(dir);
  const atD = trAt(dir, etaD);
  const low = pt.bound < TRX.Y_MIN;
  const bh = (q: number) => q * TRX.BAR_H;
  const barX = (k: number, b: number) => TRX.GROUP_X[k] + (b === 0 ? -TRX.BAR_W - TRX.BAR_GAP / 2 : TRX.BAR_GAP / 2);
  const over = pt.surr - pt.gain;
  return (
    <div className="trx" data-dir={dir} data-eta={trFmt(eta, 2)}>
      <Board
        width={TRX.W}
        height={TRX.H}
        label={`沿${TR_DIR_NAMES[dir]}走 η = ${trFmt(eta, 2)}：真实提升 ${trFmt(pt.gain)}，代理目标 ${trFmt(pt.surr)}，TRPO 的下界 ${trFmt(pt.bound)}，clip 代理 ${trFmt(pt.clip)}；平均 KL ${trFmt(pt.klMean, 4)}，最大 KL ${trFmt(pt.klMax, 4)}`}
      >
        <text className="trx__title" x={4} y={10}>
          旧策略（短横线）和走一步以后的策略（柱）
        </text>
        {pt.p.map((ps, k) => (
          <g key={k}>
            <line className="trx__axis" x1={barX(k, 0) - 4} y1={TRX.BAR_Y0} x2={barX(k, 1) + TRX.BAR_W + 4} y2={TRX.BAR_Y0} />
            {ps.map((q, b) => {
              const x = barX(k, b);
              const old = TRX.BAR_Y0 - bh(TR_P0[k][b]);
              return (
                <g key={b}>
                  <rect className="trx__bar" x={x} y={TRX.BAR_Y0 - bh(q)} width={TRX.BAR_W} height={bh(q)} />
                  <line className="trx__old" x1={x - 3} y1={old} x2={x + TRX.BAR_W + 3} y2={old} />
                  <text className="trx__prob" x={x + TRX.BAR_W / 2} y={TRX.BAR_Y0 - bh(Math.max(q, TR_P0[k][b])) - 3} textAnchor="middle">
                    {trFmt(q, 2)}
                  </text>
                  <text className="trx__tick" x={x + TRX.BAR_W / 2} y={TRX.BAR_Y0 + 10} textAnchor="middle">
                    {BAR_LABELS[k][b]}
                  </text>
                </g>
              );
            })}
            <text className="trx__state" x={TRX.GROUP_X[k]} y={TRX.BAR_Y0 + 22} textAnchor="middle">
              {STATE_NAMES[k]}
            </text>
          </g>
        ))}
        <text className="trx__title" x={4} y={TRX.Y_TOP - 8}>
          {`沿${TR_DIR_NAMES[dir]}走 η 以后，减去 J(θ)`}
        </text>
        {Y_TICKS.map((t) => (
          <g key={`y${t}`}>
            <line className={t === 0 ? 'trx__axis' : 'trx__grid'} x1={TRX.X0} y1={trY(t)} x2={TRX.X1} y2={trY(t)} />
            <text className="trx__tick" x={TRX.X0 - 4} y={trY(t) + 3} textAnchor="end">
              {trFmt(t, 1)}
            </text>
          </g>
        ))}
        {X_TICKS.map((t) => (
          <text key={`x${t}`} className="trx__tick" x={trX(t)} y={TRX.Y_BOT + 11} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="trx__tick" x={TRX.X1} y={TRX.Y_BOT + 21} textAnchor="end">
          步长 η
        </text>
        <line className="trx__now" x1={trX(eta)} y1={TRX.Y_TOP} x2={trX(eta)} y2={TRX.Y_BOT} />
        <g className="trx__clip" data-hl="clip">
          <path className="trx__hit" d={paths.clip} />
          <path className="trx__curve trx__curve--clip" d={paths.clip} />
          <circle className="trx__ring" cx={trX(eta)} cy={trY(pt.clip)} r={2.8} />
        </g>
        <g className="trx__bound" data-hl="bound">
          <path className="trx__hit" d={paths.bound} />
          <path className="trx__curve trx__curve--bound" d={paths.bound} />
          {low ? null : <circle className="trx__ring" cx={trX(eta)} cy={trY(pt.bound)} r={2.8} />}
        </g>
        <g className="trx__surr" data-hl="surr">
          <path className="trx__hit" d={paths.surr} />
          <path className="trx__curve trx__curve--surr" d={paths.surr} />
          <circle className="trx__dot" cx={trX(eta)} cy={trY(pt.surr)} r={3} />
        </g>
        <g className="trx__gain" data-hl="gain">
          <path className="trx__hit" d={paths.gain} />
          <path className="trx__curve trx__curve--gain" d={paths.gain} />
          <circle className="trx__dot" cx={trX(eta)} cy={trY(pt.gain)} r={3.5} />
        </g>
        {/* δ 的短竖线画在曲线的命中描边之上：普通梯度的方向时下界曲线正好经过它（D127） */}
        <g className="trx__step" data-hl="step">
          <line className="trx__hit" x1={trX(etaD)} y1={TRX.Y_BOT - 8} x2={trX(etaD)} y2={TRX.Y_BOT} />
          <line className="trx__delta" x1={trX(etaD)} y1={TRX.Y_BOT - 8} x2={trX(etaD)} y2={TRX.Y_BOT} />
          <text className="trx__tick" x={trX(etaD) + 6} y={TRX.Y_BOT - 3}>
            KL = δ
          </text>
        </g>
        <g className="trx__legend">
          <line className="trx__key trx__key--gain" x1={TRX.LEGEND_X[0]} y1={TRX.LEGEND_Y1} x2={TRX.LEGEND_X[0] + 14} y2={TRX.LEGEND_Y1} />
          <text x={TRX.LEGEND_X[0] + 18} y={TRX.LEGEND_Y1 + 3}>
            真实提升
          </text>
          <line className="trx__key trx__key--surr" x1={TRX.LEGEND_X[1]} y1={TRX.LEGEND_Y1} x2={TRX.LEGEND_X[1] + 14} y2={TRX.LEGEND_Y1} />
          <text x={TRX.LEGEND_X[1] + 18} y={TRX.LEGEND_Y1 + 3}>
            代理目标 L
          </text>
          <line className="trx__key trx__key--bound" x1={TRX.LEGEND_X[0]} y1={TRX.LEGEND_Y2} x2={TRX.LEGEND_X[0] + 14} y2={TRX.LEGEND_Y2} />
          <text x={TRX.LEGEND_X[0] + 18} y={TRX.LEGEND_Y2 + 3}>
            TRPO 的下界
          </text>
          <line className="trx__key trx__key--clip" x1={TRX.LEGEND_X[1]} y1={TRX.LEGEND_Y2} x2={TRX.LEGEND_X[1] + 14} y2={TRX.LEGEND_Y2} />
          <text x={TRX.LEGEND_X[1] + 18} y={TRX.LEGEND_Y2 + 3}>
            PPO 的 clip 代理
          </text>
        </g>
      </Board>
      <div className="trx__read mono">
        <p className="trx__row" data-hl="kl">
          {'平均 KL '}
          <b data-v="klmean">{trFmt(pt.klMean, 4)}</b>
          {'，最大 KL '}
          <b data-v="klmax">{trFmt(pt.klMax, 4)}</b>
          {`（η²/2 = ${trFmt((eta * eta) / 2, 4)}）`}
        </p>
        <p className="trx__row" data-hl="gain">
          {'真实提升 J(θ + ηu) − J(θ) = '}
          <b data-v="gain">{trFmt(pt.gain)}</b>
        </p>
        <p className="trx__row" data-hl="surr">
          {'代理目标 L − J(θ) = '}
          <b data-v="surr">{trFmt(pt.surr)}</b>
          {`，比真实提升${over > -0.0005 ? '高' : '低'} `}
          <b data-v="over">{trFmt(Math.abs(over))}</b>
        </p>
        <p className="trx__row" data-hl="bound">
          {'TRPO 的下界 L − C·最大 KL − J(θ) = '}
          <b data-v="bound">{trFmt(pt.bound)}</b>
          {`（C = ${trFmt(C, 1)}${low ? '，低于纵轴的下限' : ''}）`}
        </p>
        <p className="trx__row" data-hl="clip">
          {`PPO 的 clip 代理（ε = ${TR_CLIP}）− J(θ) = `}
          <b data-v="clip">{trFmt(pt.clip)}</b>
        </p>
        <p className="trx__row" data-hl="step">
          {`平均 KL 正好是 δ = ${TR_DELTA} 的一步：η = `}
          <b data-v="etad">{trFmt(etaD)}</b>
          {'，真实提升 '}
          <b data-v="gaind">{trFmt(atD.gain)}</b>
          {'，下界 '}
          <b data-v="boundd">{trFmt(atD.bound)}</b>
        </p>
      </div>
    </div>
  );
}

/** 选方向、拖步长，看真实提升、代理目标、TRPO 的下界和 PPO 的 clip 代理怎样分开（trust-region 页「图示」） */
export default function TrustRegionExplorer() {
  const n = Math.round(TR_ETA.MAX / TR_ETA.STEP);
  return (
    <Explorable
      label="信任域：在两步的玩具 MDP 上选普通梯度或自然梯度的方向，拖动步长 η，看真实提升、代理目标、TRPO 的下界和 PPO 的 clip 代理"
      params={[
        { key: 'dir', label: '方向', min: 0, max: 1, initial: 1, format: (v) => TR_DIR_NAMES[TR_DIRS[v]] },
        { key: 'eta', label: '步长 η', min: 0, max: n, initial: Math.round(TR_ETA.INIT / TR_ETA.STEP), format: (v) => trFmt(v * TR_ETA.STEP, 2) },
      ]}
    >
      {({ dir, eta }) => (
        <>
          <TrustRegionPlot dir={TR_DIRS[dir]} eta={+(eta * TR_ETA.STEP).toFixed(2)} />
          <p className="trx__note">
            {`第一步在 s₀ 选去 s₁ 还是去 s₂（奖励 0），第二步各有两个动作，拿到奖励就结束，折扣 γ = ${TR_GAMMA}。旧策略在 s₁ 已经很好，在 s₂ 还很差。方向 u 都归一化成 uᵀF̄u = 1（F̄ 是平均 KL 的 Fisher 矩阵），所以小步长时两种方向的平均 KL 都约等于 η²/2，可以在同样的 KL 下比较。代理目标 L 用旧策略的状态分布，看不到 s₀ 改了以后去 s₂ 的次数变了；C = 4γ·max|A|/(1 − γ)²。4 条轨迹全部枚举，精确算出。示意。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
