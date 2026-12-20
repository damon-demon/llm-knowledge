import { PTD_D_INIT, PTD_D_MAX, PTD_D_MIN, PTD_N, PTD_W_INIT, PTD_WS, PTDX, ptdFit, ptdLowTokens, ptdReadouts, ptdTeacher, ptdxX, ptdxY } from '../../lib/post-distill';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const f1 = (x: number) => x.toFixed(1);
const TICKS = [0, 0.2, 0.4, 0.6] as const;

/** 一个学生：折线和 12 个点，下面垫一条透明的宽线接指针 */
function Fit({ p, kind }: { p: readonly number[]; kind: 'fwd' | 'rev' }) {
  const d = p.map((x, i) => `${i ? 'L' : 'M'}${f1(ptdxX(i))} ${f1(ptdxY(x))}`).join(' ');
  return (
    <g className={`ptd__fit ptd__fit--${kind}`} data-hl={kind}>
      <path className="ptd__hit" d={d} />
      <path className="ptd__line" d={d} />
      {p.map((x, i) => (
        <circle key={i} className="ptd__dot" cx={f1(ptdxX(i))} cy={f1(ptdxY(x))} r={2.5} />
      ))}
    </g>
  );
}

/**
 * 老师的 12 根柱子和两个学生的折线：前向 KL 最小的（主色）和反向 KL 最小的（紫色）；老师给的概率不到 1% 的 token，列号是警示色。
 * 联动 key：fwd（前向的学生和它的读数 ↔ post_training_distillation.py 里 logit_kd_loss 的 return）、
 * rev（反向的学生和它的读数 ↔ opd_loss 的 return）。
 */
export function DistillPlot({ d, w }: { d: number; w: number }) {
  const t = ptdTeacher(d, w);
  const low = ptdLowTokens(t);
  const f = ptdFit(t, 'fwd');
  const r = ptdFit(t, 'rev');
  const rd = ptdReadouts(d, w);
  return (
    <div className="ptd" data-d={d} data-w={w}>
      <Board
        width={PTDX.W}
        height={PTDX.H}
        label={`老师的两个峰在 ${rd.peaks[0]} 和 ${rd.peaks[1]}、主峰占 ${Math.round(100 * w)}%：前向 KL 最小的学生峰在 ${rd.fwdAt}、σ = ${rd.fwdSig}，反向 KL 最小的学生峰在 ${rd.revAt}、σ = ${rd.revSig}`}
      >
        {TICKS.map((v) => (
          <text key={v} className="ptd__tick" x={PTDX.X0 - 4} y={f1(ptdxY(v) + 3)} textAnchor="end">
            {String(v)}
          </text>
        ))}
        <line className="ptd__axis" x1={PTDX.X0} y1={PTDX.BASE} x2={PTDX.X0 + PTD_N * PTDX.SLOT} y2={PTDX.BASE} />
        {t.map((x, i) => (
          <rect key={i} className="ptd__bar" data-i={i} x={f1(ptdxX(i) - PTDX.BAR / 2)} y={f1(ptdxY(x))} width={PTDX.BAR} height={f1(PTDX.BASE - ptdxY(x))} />
        ))}
        {t.map((_, i) => (
          <text key={i} className={low.includes(i) ? 'ptd__col ptd__col--low' : 'ptd__col'} x={f1(ptdxX(i))} y={PTDX.COL_Y} textAnchor="middle">
            {String(i + 1)}
          </text>
        ))}
        <Fit p={f.p} kind="fwd" />
        <Fit p={r.p} kind="rev" />
        <g className="ptd__key">
          <rect className="ptd__swatch" x={40} y={PTDX.LEGEND_Y - 8} width={10} height={8} />
          <text className="ptd__name" x={54} y={PTDX.LEGEND_Y}>
            老师
          </text>
          <line className="ptd__swatch-line ptd__swatch-line--fwd" x1={100} y1={PTDX.LEGEND_Y - 4} x2={114} y2={PTDX.LEGEND_Y - 4} />
          <text className="ptd__name" x={118} y={PTDX.LEGEND_Y}>
            前向 KL 最小的学生
          </text>
          <line className="ptd__swatch-line ptd__swatch-line--rev" x1={244} y1={PTDX.LEGEND_Y - 4} x2={258} y2={PTDX.LEGEND_Y - 4} />
          <text className="ptd__name" x={262} y={PTDX.LEGEND_Y}>
            反向 KL 最小的学生
          </text>
        </g>
      </Board>
      <div className="ptd__read">
        <p className="ptd__row-read ptd__row-read--t">
          {`老师：峰在 ${rd.peaks[0]} 和 ${rd.peaks[1]}，主峰占 ${Math.round(100 * w)}%；给的概率不到 1% 的 ${rd.nLow}\u00a0个 token 一共 `}
          <b data-v="tlow">{rd.tLow}</b>
        </p>
        <p className="ptd__row-read" data-hl="fwd">
          {'前向 KL（老师在前）最小的学生：峰在 '}
          <b data-v="fwdat">{rd.fwdAt}</b>
          {'、σ = '}
          <b data-v="fwdsig">{rd.fwdSig}</b>
          {'，前向 KL '}
          <b data-v="fwdkl">{rd.fwdKL}</b>
          {`；在这 ${rd.nLow}\u00a0个 token 上放了 `}
          <b data-v="fwdlow">{rd.fwdLow}</b>
        </p>
        <p className="ptd__row-read" data-hl="rev">
          {'反向 KL（学生在前）最小的学生：峰在 '}
          <b data-v="revat">{rd.revAt}</b>
          {'、σ = '}
          <b data-v="revsig">{rd.revSig}</b>
          {'，反向 KL '}
          <b data-v="revkl">{rd.revKL}</b>
          {`；在这 ${rd.nLow}\u00a0个 token 上放了 `}
          <b data-v="revlow">{rd.revLow}</b>
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：峰距（整数）和主峰占比（PTD_WS 的下标，显示成百分数） */
export const PTD_PARAMS = [
  { key: 'd', label: '峰距', min: PTD_D_MIN, max: PTD_D_MAX, initial: PTD_D_INIT, format: (v: number) => String(v) },
  { key: 'w', label: '主峰占比', min: 0, max: PTD_WS.length - 1, initial: PTD_W_INIT, format: (v: number) => `${Math.round(100 * PTD_WS[v])}%` },
];

export default function DistillExplorer() {
  return (
    <Explorable
      label="同一个老师、两个方向的 KL：拖动老师两个峰的距离和主峰占比，看前向 KL 和反向 KL 各自挑出的单峰学生"
      params={PTD_PARAMS}
    >
      {({ d, w }) => (
        <>
          <DistillPlot d={d} w={PTD_WS[w]} />
          <p className="ptd__note">
            示意：12 个 token 上编的老师分布，两个高斯形的峰（σ = 0.7）；学生只能是一个高斯形的峰，峰的位置每 0.25 一格、σ 从 0.5 到 6 每 0.25 一格，在网格上逐个试。前向 KL 要学生在老师有概率的每个地方都给概率，峰离得远时它变宽、跨过两个峰，在老师几乎不给的 token 上放了不少概率；反向 KL 只在学生自己给概率的地方算，峰距 4 以上时它贴着主峰。列号是警示色的是老师给的概率不到 1% 的 token。学生表达力够时，两个方向的最优解都是老师本身，这里的差别来自学生太简单。
          </p>
        </>
      )}
    </Explorable>
  );
}
