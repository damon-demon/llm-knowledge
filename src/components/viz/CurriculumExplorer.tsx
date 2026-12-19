import {
  DC_BATCH,
  DC_G_INIT,
  DC_GS,
  DC_BAND,
  DC_POOL_LABEL,
  DC_POOLS,
  DCX,
  dcBars,
  dcCurve,
  dcFmt,
  dcH,
  dcStats,
  dcX,
  dcY,
  dcZeroAdv,
  type DcPool,
} from '../../lib/difficulty-curriculum';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  pool: DcPool;
  G: number;
}

const Y_TICKS = [0, 0.5, 1];
const N_TICKS = [0, 20, 40];
const P_TICKS = [0, 0.2, 0.4, 0.6, 0.8, 1];
const r2 = (v: number) => Number(v.toFixed(2));

/**
 * 上面两条曲线共用纵轴 0 到 1：P₀(p) = p^G + (1 − p)^G（警示色，当前的 G）和 p(1 − p)（主色虚线，和 G 无关）。
 * 下面是题库的柱状图：11 档通过率各一根柱子，高度是题数；柱子下段（主色）是期望里一组有对有错的题数 n(1 − P₀)，上段（警示色）是全对或全错的题数 n·P₀。
 * 联动 key：zero（P₀ 曲线、柱子上段、零优势的读数 ↔ difficulty_curriculum.py 里 zero_adv_prob 的 return）、signal（p(1 − p) 曲线和方差的读数）、
 * over（过采样的读数 ↔ oversample_factor 和 groups_to_send）、filter（平衡过滤的读数 ↔ band_keep_prob）。
 */
export function CurriculumPlot({ pool, G }: Props) {
  const st = dcStats(pool, G);
  const bars = dcBars(pool, G);
  const base = DCX.HT + DCX.HH;
  const zeroPath = dcCurve((p) => dcZeroAdv(p, G));
  const sigPath = dcCurve((p) => p * (1 - p));
  return (
    <div className="dcx" data-pool={pool} data-g={G}>
      <Board width={DCX.W} height={DCX.H} label={`${DC_POOL_LABEL[pool]}的题库、每题 ${G} 个回答：零优势组的比例 ${dcFmt(st.zero)}，过采样倍数 ${dcFmt(st.factor, 2)}`}>
        <line className="dcx__axis" x1={DCX.X0} y1={dcY(0)} x2={DCX.X1} y2={dcY(0)} />
        <line className="dcx__axis" x1={DCX.X0} y1={DCX.TOP} x2={DCX.X0} y2={dcY(0)} />
        {Y_TICKS.map((t) => (
          <text key={t} className="dcx__tick" x={DCX.X0 - 4} y={dcY(t) + 3} textAnchor="end">
            {String(t)}
          </text>
        ))}
        <g className="dcx__curve dcx__curve--zero" data-hl="zero">
          <path className="dcx__line" d={zeroPath} />
          <path className="dcx__hit" d={zeroPath} />
        </g>
        <g className="dcx__curve dcx__curve--signal" data-hl="signal">
          <path className="dcx__line" d={sigPath} />
          <path className="dcx__hit" d={sigPath} />
        </g>
        <g className="dcx__key dcx__key--zero" data-hl="zero">
          <line className="dcx__line" x1={DCX.X0} y1={10} x2={DCX.X0 + 14} y2={10} />
          <text className="dcx__name" x={DCX.X0 + 18} y={13}>
            {`P₀：一组 ${G} 个全对或全错的概率`}
          </text>
        </g>
        <g className="dcx__key dcx__key--signal" data-hl="signal">
          <line className="dcx__line" x1={DCX.X0 + 196} y1={10} x2={DCX.X0 + 210} y2={10} />
          <text className="dcx__name" x={DCX.X0 + 214} y={13}>
            p(1 − p)
          </text>
        </g>
        <line className="dcx__axis" x1={DCX.X0 - 9} y1={base} x2={DCX.X1 + 9} y2={base} />
        {N_TICKS.map((t) => (
          <text key={t} className="dcx__tick" x={DCX.X0 - 13} y={base - dcH(t) + 3} textAnchor="end">
            {String(t)}
          </text>
        ))}
        {bars.map((b, k) => {
          const x = dcX(b.p) - DCX.BW / 2;
          const hz = dcH(b.zero);
          const hm = dcH(b.n - b.zero);
          return (
            <g key={k} className="dcx__bar" data-k={k} data-n={b.n} data-zero={dcFmt(b.zero, 2)}>
              <rect className="dcx__mix" x={x} y={r2(base - hm)} width={DCX.BW} height={hm} />
              <rect className="dcx__zero" x={x} y={r2(base - hm - hz)} width={DCX.BW} height={hz} data-hl="zero" />
            </g>
          );
        })}
        <g className="dcx__key">
          <rect className="dcx__mix" x={DCX.X0} y={130} width={10} height={8} />
          <text className="dcx__name" x={DCX.X0 + 14} y={137}>
            组里有对有错
          </text>
        </g>
        <g className="dcx__key" data-hl="zero">
          <rect className="dcx__zero" x={DCX.X0 + 94} y={130} width={10} height={8} />
          <text className="dcx__name" x={DCX.X0 + 108} y={137}>
            全对或全错（期望的题数）
          </text>
        </g>
        {P_TICKS.map((t) => (
          <text key={t} className="dcx__tick" x={dcX(t)} y={base + 12} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="dcx__tick" x={DCX.X1 + 9} y={base + 25} textAnchor="end">
          通过率 p
        </text>
      </Board>
      <div className="dcx__read">
        <p className="dcx__row" data-hl="zero">
          {'零优势组的比例：'}
          <b data-v="zero">{dcFmt(st.zero)}</b>
        </p>
        <p className="dcx__row" data-hl="over">
          {'过采样倍数（平均每得到一个有效组要采的组数）：'}
          <b data-v="factor">{dcFmt(st.factor, 2)}</b>
        </p>
        <p className="dcx__row" data-hl="over">
          {`凑满 ${DC_BATCH} 个有效组平均要采 `}
          <b data-v="fill">{`${dcFmt(st.fill.mean, 2)} 组`}</b>
          {'，一轮一次发 '}
          <b data-v="send">{`${st.fill.send} 组`}</b>
        </p>
        <p className="dcx__row" data-hl="signal">
          {'组内 reward 方差的期望（除以 G）：'}
          <b data-v="var">{dcFmt(st.variance)}</b>
        </p>
        <p className="dcx__row" data-hl="filter">
          {`平衡过滤（组内通过率在 [${DC_BAND.LO}, ${DC_BAND.HI}] 的组留下）：留下 `}
          <b data-v="band">{dcFmt(st.band)}</b>
          {'，过采样倍数 '}
          <b data-v="band-factor">{dcFmt(st.bandFactor, 2)}</b>
        </p>
      </div>
    </div>
  );
}

export default function CurriculumExplorer() {
  return (
    <Explorable
      label="三个题库的通过率分布：切换题库、拖动每题的回答数 G，看零优势组的比例、过采样倍数、组内 reward 方差的期望和平衡过滤留下的组"
      params={[
        { key: 'pool', label: '题库', min: 0, max: DC_POOLS.length - 1, initial: 1, format: (v) => DC_POOL_LABEL[DC_POOLS[v]] },
        { key: 'g', label: '每题的回答数 G', min: 0, max: DC_GS.length - 1, initial: DC_G_INIT, format: (v) => String(DC_GS[v]) },
      ]}
    >
      {({ pool, g }) => (
        <>
          <CurriculumPlot pool={DC_POOLS[pool]} G={DC_GS[g]} />
          <p className="dcx__note">{`每个题库 110 道题，按当前模型的通过率 p 分成 0、0.1、…、1 共 11 档。同一道题的 G 个回答相互独立、答对的概率都是 p，一组全对或全错的概率是 P₀ = p^G + (1 − p)^G，这时组内的优势全是 0。读数都是按题数加权的精确期望，没有算训练中 p 的变化。示意。`}</p>
        </>
      )}
    </Explorable>
  );
}
