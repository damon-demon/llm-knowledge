import { coverageLimit, crossing, passCurve, PK, PK_BASE, PK_INIT, pkFmt, pkPath, pkX, pkY, sharpen } from '../../lib/pass-at-k';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const X_TICKS = [1, 4, 16, 64, 256, 1024];
const Y_TICKS = [0, 0.25, 0.5, 0.75, 1];

interface Props {
  lam: number;
  log2k: number;
  rescue: boolean;
}

/**
 * 横轴是 k（对数轴，1 到 1024），纵轴是题目集合上的 pass@k。虚线是底座，主色实线是玩具 RL 之后；
 * 竖线和两个圆点标出当前的 k，空心圆是 RL 第一次低于底座的交叉点。最下面一行是图例。
 * 联动 key：rl（RL 的曲线、它上面的点、当前 k 的读数一行 ↔ rl_reasoning_boundary.py 里 sharpen 挪 logit 的一行）；
 * cross（交叉点的竖线和空心圆、交叉点的读数一行 ↔ crossing 里二分的一行）。
 */
export function PassKCurves({ lam, log2k, rescue }: Props) {
  const k = 2 ** log2k;
  const rl = sharpen(PK_BASE, lam, rescue);
  const base1 = passCurve(PK_BASE, 1);
  const rl1 = passCurve(rl, 1);
  const bk = passCurve(PK_BASE, k);
  const rk = passCurve(rl, k);
  const cross = crossing(PK_BASE, rl);
  const x = pkX(k);
  const why = lam === 0 ? '（λ = 0，两条曲线重合）' : '（RL 处处不低于底座）';
  return (
    <div className="pkx" data-mode={rescue ? 'rescue' : 'sharpen'}>
      <Board width={PK.W} height={PK.H} label={`锐化强度 λ = ${lam.toFixed(1)}，k = ${k}：底座的 pass@k ${pkFmt(bk)}，RL 之后 ${pkFmt(rk)}；${cross === null ? '没有交叉点' : `k ≈ ${cross.toFixed(1)} 处 RL 被底座反超`}`}>
        {Y_TICKS.map((t) => (
          <g key={`y${t}`}>
            <line className="pkx__grid" x1={PK.X0} y1={pkY(t)} x2={PK.X1} y2={pkY(t)} />
            <text className="pkx__tick" x={PK.X0 - 4} y={pkY(t) + 3} textAnchor="end">
              {String(t)}
            </text>
          </g>
        ))}
        {X_TICKS.map((t) => (
          <text key={`x${t}`} className="pkx__tick" x={pkX(t)} y={PK.Y0 + 12} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <line className="pkx__axis" x1={PK.X0} y1={PK.Y0} x2={PK.X1} y2={PK.Y0} />
        <line className="pkx__axis" x1={PK.X0} y1={PK.Y0} x2={PK.X0} y2={PK.Y1} />
        <text className="pkx__tick" x={PK.X1} y={PK.Y0 + 24} textAnchor="end">
          采样数 k（对数轴）
        </text>
        <line className="pkx__now" x1={x} y1={PK.Y0} x2={x} y2={PK.Y1} />
        <g className="pkx__base">
          <path className="pkx__curve" d={pkPath(PK_BASE)} />
          <circle className="pkx__dot" cx={x} cy={pkY(bk)} r={3} />
        </g>
        <g className="pkx__rl" data-hl="rl">
          <path className="pkx__hit" d={pkPath(rl)} />
          <path className="pkx__curve" d={pkPath(rl)} />
          <circle className="pkx__dot" cx={x} cy={pkY(rk)} r={3.5} />
        </g>
        {cross !== null && (
          <g className="pkx__cross" data-hl="cross">
            <line className="pkx__hit" x1={pkX(cross)} y1={PK.Y0} x2={pkX(cross)} y2={pkY(passCurve(PK_BASE, cross))} />
            <line className="pkx__crossline" x1={pkX(cross)} y1={PK.Y0} x2={pkX(cross)} y2={pkY(passCurve(PK_BASE, cross))} />
            <circle className="pkx__crossdot" cx={pkX(cross)} cy={pkY(passCurve(PK_BASE, cross))} r={4.5} />
          </g>
        )}
        <g className="pkx__legend">
          <line className="pkx__key pkx__key--rl" x1={PK.X0} y1={PK.LEGEND_Y} x2={PK.X0 + 18} y2={PK.LEGEND_Y} />
          <text x={PK.X0 + 22} y={PK.LEGEND_Y + 3}>
            RL 之后
          </text>
          <line className="pkx__key pkx__key--base" x1={PK.X0 + 100} y1={PK.LEGEND_Y} x2={PK.X0 + 118} y2={PK.LEGEND_Y} />
          <text x={PK.X0 + 122} y={PK.LEGEND_Y + 3}>
            底座
          </text>
          <circle className="pkx__crossdot" cx={PK.X0 + 190} cy={PK.LEGEND_Y} r={4} />
          <text x={PK.X0 + 198} y={PK.LEGEND_Y + 3}>
            交叉点
          </text>
        </g>
      </Board>
      <div className="pkx__read mono">
        <p data-pkx="one">
          {'pass@1：底座 '}
          <b data-v="base1">{pkFmt(base1)}</b>
          {'，RL '}
          <b data-v="rl1">{pkFmt(rl1)}</b>
        </p>
        <p className="pkx__row" data-pkx="k" data-hl="rl">
          {`pass@${k}：底座 `}
          <b data-v="basek">{pkFmt(bk)}</b>
          {'，RL '}
          <b data-v="rlk">{pkFmt(rk)}</b>
        </p>
        {cross === null ? (
          <p className="pkx__row" data-pkx="cross" data-hl="cross">
            {'交叉点：'}
            <b data-v="cross">没有</b>
            {why}
          </p>
        ) : (
          <p className="pkx__row" data-pkx="cross" data-hl="cross">
            {'交叉点：k ≈ '}
            <b data-v="cross">{cross.toFixed(1)}</b>
          </p>
        )}
        <p data-pkx="limit">
          {'k → ∞：两条都趋于 '}
          <b data-v="limit">{pkFmt(coverageLimit(PK_BASE))}</b>
          {'（底座解得出的题占的比例）'}
        </p>
      </div>
    </div>
  );
}

/** 拖动锐化强度 λ 和 k、切换玩具 RL 的两种做法，看 pass@k 曲线在哪里交叉（rl-reasoning-boundary 页「图示」） */
export default function PassKExplorer() {
  return (
    <Explorable
      label="pass@k 之争：拖动锐化强度 λ 和采样数 k，切换只锐化已解的题或也提升零成功的题，看 RL 之后的 pass@k 在哪里被底座反超"
      params={[
        { key: 'lam', label: '锐化强度 λ', min: 0, max: 30, initial: PK_INIT.lam * 10, format: (v) => (v / 10).toFixed(1) },
        { key: 'k', label: 'k', min: 0, max: PK.LOG2_MAX, initial: PK_INIT.log2k, format: (v) => String(2 ** v) },
        { key: 'm', label: '玩具 RL', min: 0, max: 1, initial: PK_INIT.rescue ? 1 : 0, format: (v) => (v === 0 ? '只锐化已解的题' : '也提升零成功的题') },
      ]}
    >
      {({ lam, k, m }) => (
        <>
          <PassKCurves lam={lam / 10} log2k={k} rescue={m === 1} />
          <p className="pkx__note">
            12 道题，底座的成功率从 0.95 到 0.01，最后两道是 0。玩具的 RL 只挪每道题的 logit：「只锐化已解的题」按组里 8 条回答至少一条对的概率 e 挪 λ(2e − 1)，e 不到一半的题（底座成功率低于约 0.083）被往下挪（这是玩具的假设：组里很少采到对的题，概率被别的题的更新挤走）；「也提升零成功的题」每道底座能解的题都往上挪 λ。成功率为 0 的题怎么挪都还是 0。曲线和读数按公式精确算出。示意：这是一个玩具模型，每道题的 logit 各挪各的，不是 2610.39295 的指数倾斜模型，也不是论文里的实测曲线。
          </p>
        </>
      )}
    </Explorable>
  );
}
