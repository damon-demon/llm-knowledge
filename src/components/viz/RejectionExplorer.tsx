import { RS_BAND_NAMES, RS_BANDS, RS_CAP_INIT, RS_CAPS, RS_EXTRA, RS_K_INIT, RS_KS, RS_P, RSX, rsBandCounts, rsFmtCap, rsReadouts, rsShares, rsTotals, rsxBarX, rsxStack, rsxY } from '../../lib/rejection-sampling';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  k: number;
  /** 每道题最多留几条，null 是不限 */
  cap: number | null;
  resample: boolean;
}

const ROW = 12;
const Y_TICKS = [0, 0.5, 1];
const LEGEND_X = { easy: 4, mid: 44, hard: 84 } as const;

/**
 * 左边 20 根柱是 20 道题（通过率从高到低），柱高是这道题留下样本的概率，颜色按难度分档；补采时，补采多留下的一截画在柱顶，虚线框。
 * 右边两根堆叠柱是三档在 20 道题里和在保留的样本（期望）里的占比。
 * 联动 key：keep（20 根柱和第一行读数 ↔ sft_data_synthesis.py 里 keep_prob 的 return）、resample（补采多留下的一截和图例 ↔ prompt_stats 里补采的一行）、
 * cap（第二行读数 ↔ capped_mean 里按上限截断的一行）、hard（两根堆叠柱的难题一段和第三行读数 ↔ totals 里算占比的一行）、budget（第四行读数 ↔ prompt_stats 里采样数的一行）。
 */
export function RejectionPlot({ k, cap, resample }: Props) {
  const t = rsTotals(k, cap, resample);
  const rd = rsReadouts(k, cap, resample);
  const sh = rsShares(t);
  const n = rsBandCounts();
  const base = RSX.TOP + RSX.PH;
  const stacks = [
    { key: 'prompts', name: '题目', segs: rsxStack(sh.prompts) },
    { key: 'kept', name: '样本', segs: rsxStack(sh.kept) },
  ];
  return (
    <div className="rsx" data-k={k} data-cap={rsFmtCap(cap)} data-resample={resample ? 1 : 0}>
      <Board width={RSX.W} height={RSX.H} label={`每道题采 ${k} 个、${cap === null ? '留的条数不限' : `最多留 ${cap} 条`}、${resample ? '补采' : '不补采'}：留下样本的题（期望）${rd.prompts} 道，难题占保留样本的 ${rd.share}`}>
        {RS_BANDS.map((b) => (
          <g key={b} className="rsx__key">
            <rect className={`rsx__swatch rsx__swatch--dead rsx__bar--${b}`} x={LEGEND_X[b]} y={ROW - 8} width={10} height={8} />
            <text className="rsx__name" x={LEGEND_X[b] + 14} y={ROW}>
              {RS_BAND_NAMES[b]}
            </text>
          </g>
        ))}
        {resample && (
          <g className="rsx__key" data-hl="resample">
            <rect className="rsx__swatch rsx__extra" x={124} y={ROW - 8} width={10} height={8} />
            <text className="rsx__name" x={138} y={ROW}>
              补采以后多留下的
            </text>
          </g>
        )}
        <line className="rsx__axis" x1={RSX.X0} y1={base} x2={RSX.X0 + RS_P.length * RSX.SLOT} y2={base} />
        <line className="rsx__axis" x1={RSX.X0} y1={RSX.TOP} x2={RSX.X0} y2={base} />
        {Y_TICKS.map((v) => (
          <text key={`y${v}`} className="rsx__tick" x={RSX.X0 - 4} y={rsxY(v) + 3} textAnchor="end">
            {`${100 * v}%`}
          </text>
        ))}
        <g className="rsx__bars" data-hl="keep">
          {t.rows.map((r, i) => (
            <rect key={i} className={`rsx__bar rsx__bar--${r.band}`} data-i={i} x={rsxBarX(i)} y={rsxY(r.base)} width={RSX.BAR} height={Number((base - rsxY(r.base)).toFixed(2))} />
          ))}
        </g>
        {resample && (
          <g className="rsx__extras" data-hl="resample">
            {t.rows.map((r, i) => (
              <rect key={i} className={`rsx__extra rsx__extra--${r.band}`} data-i={i} x={rsxBarX(i)} y={rsxY(r.keep)} width={RSX.BAR} height={Number((rsxY(r.base) - rsxY(r.keep)).toFixed(2))} />
            ))}
          </g>
        )}
        {stacks.map((s, j) => (
          <g key={s.key} className={`rsx__stack rsx__stack--${s.key}`}>
            {s.segs.map((g) =>
              g.band === 'hard' ? (
                <rect key={g.band} className="rsx__seg rsx__bar--hard" data-hl="hard" x={RSX.SX[j]} y={g.y} width={RSX.SW} height={g.h} />
              ) : (
                <rect key={g.band} className={`rsx__seg rsx__seg--dead rsx__bar--${g.band}`} x={RSX.SX[j]} y={g.y} width={RSX.SW} height={g.h} />
              ),
            )}
            <text className="rsx__tick" x={RSX.SX[j] + RSX.SW / 2} y={base + 12} textAnchor="middle">
              {s.name}
            </text>
          </g>
        ))}
        <text className="rsx__tick" x={4} y={base + 28}>
          横轴是 20 道题（通过率从高到低），柱高是这道题留下样本的概率
        </text>
      </Board>
      <div className="rsx__read">
        <p className="rsx__row" data-hl="keep">
          {'留下样本的题（期望）：'}
          <b data-v="prompts">{rd.prompts}</b>
          {' 道，其中难题 '}
          <b data-v="hard">{rd.hard}</b>
          {` 道（共 ${n.hard} 道）`}
        </p>
        <p className="rsx__row" data-hl="cap">
          {'保留的样本（期望）：'}
          <b data-v="kept">{rd.kept}</b>
          {' 条'}
        </p>
        <p className="rsx__row" data-hl="hard">
          {'难题占保留样本的 '}
          <b data-v="share">{rd.share}</b>
          {`（占题目的 ${(100 * n.hard) / RS_P.length}%）`}
        </p>
        <p className="rsx__row" data-hl="budget">
          {'总采样数（期望）：'}
          <b data-v="samples">{rd.samples}</b>
          {' 次'}
        </p>
      </div>
    </div>
  );
}

export default function RejectionExplorer() {
  return (
    <Explorable
      label="拒绝采样留下的数据偏向容易的题：拖动每道题的采样数 k、每道题最多留几条，打开补采，看留下样本的题、保留的样本里难题的占比和总采样数"
      params={[
        { key: 'k', label: '采样数 k', min: 0, max: RS_KS.length - 1, initial: RS_K_INIT, format: (v) => String(RS_KS[v]) },
        { key: 'c', label: '最多留几条', min: 0, max: RS_CAPS.length - 1, initial: RS_CAP_INIT, format: (v) => rsFmtCap(RS_CAPS[v]) },
        { key: 'r', label: `补采 ${RS_EXTRA}k 个`, min: 0, max: 1, initial: 0, format: (v) => (v ? '开' : '关') },
      ]}
    >
      {({ k, c, r }) => (
        <>
          <RejectionPlot k={RS_KS[k]} cap={RS_CAPS[c]} resample={r === 1} />
          <p className="rsx__note">
            {`示意：20 道题的通过率 p 是编的，从 0.9 降到 0.02；易、中、难按 p ≥ 0.5、0.1 ≤ p < 0.5、p < 0.1 分，各 5、7、8 道。每道题采 k 个、留下答对的，最多留滑块定的条数；「补采 ${RS_EXTRA}k 个」打开时，一条都没留下的题再采 ${RS_EXTRA}k 个。所有的数都按二项分布精确算，占比是两个期望之比，没有随机采样。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
