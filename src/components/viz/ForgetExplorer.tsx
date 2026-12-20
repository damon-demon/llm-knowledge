import { CF_LAM_INIT, CF_LAM_STEPS, CF_P0, CF_S, CF_TARGET_INIT, CF_TARGET_NAMES, CFX, cfMix, cfPct, cfProj, cfReadouts, cfSuccess, cfTarget, cfxBase, cfxH, cfxX } from '../../lib/forgetting';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const ROWS = [
  { name: '底座 π₀', hl: undefined },
  { name: 'KL 最小解', hl: 'proj' },
  { name: 'SFT', hl: 'sft' },
] as const;
const S_NAMES = CF_S.map((j) => j + 1).join('、');

function Row({ r, p }: { r: number; p: readonly number[] }) {
  const base = cfxBase(r);
  const bars = p.map((x, j) => {
    const s = CF_S.includes(j);
    const h = cfxH(x);
    return (
      <g key={j}>
        <rect className={s ? 'cfx__bar cfx__bar--s' : 'cfx__bar cfx__bar--o'} data-j={j} x={cfxX(j)} y={base - h} width={CFX.BAR} height={h} />
        {s && (
          <text className="cfx__val" x={cfxX(j) + CFX.BAR / 2} y={base - h - 3} textAnchor="middle">
            {cfPct(x).replace('%', '')}
          </text>
        )}
      </g>
    );
  });
  const hl = ROWS[r].hl;
  return (
    <g className={`cfx__row cfx__row--${r}`}>
      <text className="cfx__name" x={CFX.NAME_X} y={base - 14} textAnchor="end">
        {ROWS[r].name}
      </text>
      <line className="cfx__axis" x1={CFX.X0} y1={base} x2={CFX.X0 + CF_P0.length * CFX.SLOT} y2={base} />
      {hl ? (
        <g className="cfx__bars" data-hl={hl}>
          <rect className="cfx__hit" x={CFX.X0} y={base - CFX.PH - 4} width={CF_P0.length * CFX.SLOT} height={CFX.PH + 4} />
          {bars}
        </g>
      ) : (
        <g className="cfx__bars cfx__bars--base">{bars}</g>
      )}
    </g>
  );
}

/**
 * 三行柱状图：底座、KL 最小解、SFT 在 8 个回答上的概率；S 里的柱是主色、标着百分数，其余是灰的。
 * 联动 key：proj（KL 最小解一行和它的读数 ↔ catastrophic_forgetting.py 里 kl_minimal_solution 的 return）、
 * sft（SFT 一行和它的读数 ↔ sft_mix 的 return）、succ（成功率一行 ↔ success 的 return）。
 */
export function ForgetPlot({ target, lam }: { target: number; lam: number }) {
  const sft = cfMix(cfTarget(target), lam);
  const proj = cfProj(lam);
  const rd = cfReadouts(target, lam);
  return (
    <div className="cfx" data-target={target} data-lam={lam}>
      <Board
        width={CFX.W}
        height={CFX.H}
        label={`SFT 的示范是${CF_TARGET_NAMES[target]}、λ = ${lam.toFixed(1)}：新任务的成功率 ${rd.succ}，KL 最小解的 KL(π‖π₀) 是 ${rd.klProj}，SFT 的是 ${rd.klSft}`}
      >
        {CF_P0.map((_, j) => (
          <text key={j} className={CF_S.includes(j) ? 'cfx__col cfx__col--s' : 'cfx__col'} x={cfxX(j) + CFX.BAR / 2} y={CFX.HEAD_Y} textAnchor="middle">
            {String(j + 1)}
          </text>
        ))}
        <Row r={0} p={CF_P0} />
        <Row r={1} p={proj} />
        <Row r={2} p={sft} />
        <g className="cfx__key">
          <rect className="cfx__swatch cfx__bar--s" x={4} y={CFX.LEGEND_Y - 8} width={10} height={8} />
          <text className="cfx__name cfx__name--key" x={18} y={CFX.LEGEND_Y}>
            {`新任务认为对的回答（${S_NAMES}）`}
          </text>
          <rect className="cfx__swatch cfx__bar--o" x={210} y={CFX.LEGEND_Y - 8} width={10} height={8} />
          <text className="cfx__name cfx__name--key" x={224} y={CFX.LEGEND_Y}>
            其他回答
          </text>
        </g>
      </Board>
      <div className="cfx__read">
        <p className="cfx__row-read" data-hl="succ">
          {'新任务的成功率（两行一样）：'}
          <b data-v="succ">{rd.succ}</b>
          {`，底座是 ${cfPct(cfSuccess(CF_P0))}`}
        </p>
        <p className="cfx__row-read" data-hl="proj">
          {'KL 最小解的 KL(π‖π₀)：'}
          <b data-v="klproj">{rd.klProj}</b>
          {`，成功率到 100% 时是 −log π₀(S) = ${rd.floor}`}
        </p>
        <p className="cfx__row-read" data-hl="sft">
          {'SFT 的 KL(π‖π₀)：'}
          <b data-v="klsft">{rd.klSft}</b>
        </p>
      </div>
    </div>
  );
}

export const CF_PARAMS = [
  { key: 't', label: 'SFT 目标', min: 0, max: CF_TARGET_NAMES.length - 1, initial: CF_TARGET_INIT, format: (v: number) => CF_TARGET_NAMES[v] },
  { key: 'l', label: '进度 λ', min: 0, max: CF_LAM_STEPS, initial: CF_LAM_INIT, format: (v: number) => (v / CF_LAM_STEPS).toFixed(1) },
];

export default function ForgetExplorer() {
  return (
    <Explorable
      label="同样的成功率、不同的 KL：拖动 SFT 的示范和进度 λ，看底座、KL 最小解和 SFT 在 8 个回答上的概率，新任务的成功率和离底座的 KL(π‖π₀)"
      params={CF_PARAMS}
    >
      {({ t, l }) => (
        <>
          <ForgetPlot target={t} lam={l / CF_LAM_STEPS} />
          <p className="cfx__note">
            {`示意：一道题的 8 个回答，底座的概率是编的，新任务认为答案 ${S_NAMES} 对（底座合计 ${cfPct(cfSuccess(CF_P0))}）。两行都是底座和各自终点按概率的混合 (1 − λ)π₀ + λ·终点，λ 是走向终点的进度（按概率走直线只是为了在同样的成功率下比较，不是训练真正走过的路），同一个 λ 下成功率一样。KL 最小解的终点是底座限制在 S 上再归一化，这样混合出来的正好是同样成功率下 KL(π‖π₀) 最小的分布；SFT 的终点是示范：只给一个答案、S 里均匀，或者按底座的比例（这时和 KL 最小解一样）。图里的 KL 都是 KL(π‖π₀)；RL's Razor 预测遗忘的经验规律用的是新任务提示上的 KL(π₀‖π)，π 给 0 的回答上它是无穷大。这条规律是论文在实验里看到的，不是这张图证明的。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
