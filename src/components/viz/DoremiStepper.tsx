import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';
import { DRM_C, DRM_DOMAINS, DRM_ETA, DRM_EXCESS, DRX, drmFmt, drmFmtLoss, drmRun, drxBar, drxCellX, drxRowY } from '../../lib/doremi';

const run = drmRun(DRM_EXCESS, DRM_ETA, DRM_C);
const first = run.rounds[0];
const list = (w: readonly number[]) => DRM_DOMAINS.map((d, i) => `${d} ${drmFmt(w[i])}`).join('、');

export const DRM_STEPS: StepDef[] = [
  {
    title: '每个 token 的超额 loss',
    caption: `三个领域各取 4 个 token，格子里是代理模型和参考模型的 loss 之差 ℓ_θ − ℓ_ref。负的格子是代理模型已经比参考模型好的 token。权重从均匀的 1/3 开始。`,
  },
  {
    title: '截断到 0，按领域平均',
    caption: `负的差截断成 0（虚线框），再按这个领域的 token 数平均，得到超额 loss λ：${DRM_DOMAINS.map((d, i) => `${d} ${drmFmt(first.lam[i])}`).join('、')}。截断是逐个 token 做的，先平均再截断会让好的 token 抵消差的 token。`,
  },
  {
    title: '乘上 exp(ηλ)，归一化',
    caption: `每个领域的权重乘上 exp(ηλ)（η = ${DRM_ETA}），再除以总和：${list(first.upd)}。只有 exp(ηλ) 高于加权平均的领域权重变大，空心的框是更新前的权重。`,
  },
  {
    title: '和均匀分布混合',
    caption: `(1 − c) 乘上更新后的权重，加上 c 乘上均匀分布 1/3：${list(first.w)}。这里 c = ${DRM_C}，让混合看得出来；论文是 10⁻³。这是 v3 起的值，v1、v2 是 10⁻⁴。`,
  },
  {
    title: '各轮权重的平均',
    caption: `三轮的超额 loss 各不相同（代理模型在变好），每轮更新一次：${run.rounds.map((r, t) => `第 ${t + 1} 轮 ${r.w.map(drmFmt).join(' / ')}`).join('，')}。输出的是三轮的平均 ${list(run.mean)}，拿去训大模型。示意：超额 loss 是编的。`,
  },
];

export function DoremiFigure({ step }: { step: number }) {
  if (!(Number.isInteger(step) && step >= 0 && step < DRM_STEPS.length)) throw new Error(`step ${step} out of range`);
  const raw = step === 0;
  const bars = step === 2 ? first.upd : step === 3 ? first.w : step === 4 ? run.mean : null;
  const barKey = step === 2 ? 'upd' : step === 3 ? 'smooth' : 'avg';
  return (
    <div className="drx" data-step={step}>
      <Board width={DRX.W} height={DRX.H} label={`DoReMi 第 ${step + 1} 步：${DRM_STEPS[step].title}`}>
        <text className="drx__head" x={DRX.CELL_X} y={DRX.TOP - 10}>
          {raw ? '每个 token 的 ℓ_θ − ℓ_ref' : '截断到 0 以后'}
        </text>
        {step >= 1 && (
          <text className="drx__head" x={DRX.LAM_X} y={DRX.TOP - 10}>
            λ
          </text>
        )}
        {bars && (
          <text className="drx__head" x={DRX.BAR_X} y={DRX.TOP - 10}>
            {step === 4 ? '三轮的平均' : '权重'}
          </text>
        )}
        {DRM_DOMAINS.map((d, i) => {
          const y = drxRowY(i);
          return (
            <g key={d} className="drx__dom" data-dom={i}>
              <text className="drx__name" x={4} y={y + 15}>
                {d}
              </text>
              <g className="drx__cells" data-hl={raw ? 'excess' : 'lam'}>
                {DRM_EXCESS[0][i].map((x, j) => {
                  const clip = !raw && x < 0;
                  return (
                    <g key={j}>
                      <rect className={`drx__cell${clip ? ' drx__cell--clip' : ''}${x < 0 ? ' drx__cell--neg' : ''}`} x={drxCellX(j)} y={y} width={DRX.CELL_W} height={DRX.CELL_H} />
                      <text className="drx__v" x={drxCellX(j) + DRX.CELL_W / 2} y={y + 15} textAnchor="middle">
                        {drmFmtLoss(raw ? x : first.clipped[i][j])}
                      </text>
                    </g>
                  );
                })}
              </g>
              {step >= 1 && (
                <text className="drx__lam" x={DRX.LAM_X} y={y + 15} data-hl="lam">
                  {drmFmt(first.lam[i])}
                </text>
              )}
              {bars && (
                <g className="drx__bar" data-hl={barKey}>
                  <rect className="drx__fill" x={DRX.BAR_X} y={y + 3} width={drxBar(bars[i])} height={DRX.CELL_H - 6} />
                  {step === 2 && <rect className="drx__prev" x={DRX.BAR_X} y={y + 3} width={drxBar(1 / 3)} height={DRX.CELL_H - 6} />}
                  {step === 4 &&
                    run.rounds.map((r, t) => (
                      <line key={t} className="drx__tick" x1={DRX.BAR_X + drxBar(r.w[i])} y1={y} x2={DRX.BAR_X + drxBar(r.w[i])} y2={y + DRX.CELL_H} />
                    ))}
                </g>
              )}
            </g>
          );
        })}
      </Board>
      <div className="drx__read">
        {step === 0 && <p className="drx__row">起点的权重：{list([1 / 3, 1 / 3, 1 / 3])}</p>}
        {step >= 1 && (
          <p className="drx__row" data-hl="lam">
            λ：<b data-v="lam">{first.lam.map(drmFmt).join(' / ')}</b>
          </p>
        )}
        {step >= 2 && (
          <p className="drx__row" data-hl="upd">
            乘上 exp(ηλ) 再归一化：<b data-v="upd">{first.upd.map(drmFmt).join(' / ')}</b>
          </p>
        )}
        {step >= 3 && (
          <p className="drx__row" data-hl="smooth">
            和均匀分布混合（c = {DRM_C}）：<b data-v="w">{first.w.map(drmFmt).join(' / ')}</b>
          </p>
        )}
        {step === 4 && (
          <p className="drx__row" data-hl="avg">
            三轮的平均：<b data-v="mean">{run.mean.map(drmFmt).join(' / ')}</b>
          </p>
        )}
      </div>
    </div>
  );
}

export default function DoremiStepper() {
  return (
    <Stepper label="DoReMi 在三个玩具领域上的一轮更新：超额 loss 截断到 0、按领域平均，权重乘上 exp(ηλ) 再归一化、和均匀分布混合，最后取三轮权重的平均" steps={DRM_STEPS}>
      {(step) => <DoremiFigure step={step} />}
    </Stepper>
  );
}
