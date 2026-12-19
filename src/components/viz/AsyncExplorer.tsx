import { AR, AR_ETA, AR_TAIL_LABEL, AR_TAILS, ARX, arFmt, arPct, arRun, arX, arY, type ArTail } from '../../lib/async-rollout';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  tail: ArTail;
  eta: number;
  partial: boolean;
}

const T_TICKS = [0, 12, 24, 36, 48, 60, 72];
const ROWS = ['槽 1', '槽 2', '槽 3', '槽 4', '训练端'];
const GAPS = [0, 1, 2, 3];

/**
 * 4 个生成槽和训练端的时间线，横轴 0 到 72 格，三种长尾、η 和 partial rollout 的开关都用同一把尺子。
 * 每段是一个请求在一个版本下写的部分，颜色是这一段的版本差（0、1 用主色，2、3 用警示色，同一种颜色里版本差大的颜色浓）；
 * 换了权重以后接着写的段加虚线框。训练端的块是第 k 次更新，竖虚线是生成端换上新权重的时刻。
 * 联动 key：util（训练端的块、用时和利用率的读数 ↔ async_rollout.py 里算利用率的一行）、
 * stale（版本差不是 0、又不是接着写的段、图例的 1 到 3、版本差的读数 ↔ 记版本差的一行）、
 * partial（接着写的段、图例的虚线框、换了权重的回答数 ↔ partial rollout 换权重的一行）、admit（放行规则的读数 ↔ 放行的条件）。
 */
export function AsyncPlot({ tail, eta, partial }: Props) {
  const r = arRun(tail, eta, partial);
  const yAxis = arY(AR.S) + ARX.BH + 4;
  return (
    <div className="arx" data-tail={tail} data-eta={eta} data-partial={partial ? 'on' : 'off'}>
      <Board
        width={ARX.W}
        height={ARX.H}
        label={`长尾${AR_TAIL_LABEL[tail]}、η = ${eta}、partial rollout ${partial ? '开' : '关'}：6 次更新用了 ${r.T} 格，生成端的利用率 ${arPct(r.util)}`}
      >
        <text className="arx__name" x={ARX.X0} y={11}>
          版本差
        </text>
        {GAPS.map((g) => (
          <g key={g} className="arx__key" data-gap={g} {...(g > 0 ? { 'data-hl': 'stale' } : {})}>
            <rect className={`arx__seg arx__seg--s${g}`} x={ARX.X0 + 34 + g * 20} y={3} width={12} height={9} />
            <text className="arx__name" x={ARX.X0 + 48 + g * 20} y={11}>
              {String(g)}
            </text>
          </g>
        ))}
        <g className="arx__key" data-hl="partial">
          <rect className="arx__seg arx__seg--s0 arx__seg--resumed" x={ARX.X0 + 124} y={3} width={12} height={9} />
          <text className="arx__name" x={ARX.X0 + 140} y={11}>
            换权重以后接着写的部分
          </text>
        </g>
        {ROWS.map((name, k) => (
          <text key={name} className="arx__row" x={ARX.LX} y={arY(k) + 10} textAnchor="end">
            {name}
          </text>
        ))}
        {r.switches.map((s) => (
          <line key={s.v} className="arx__switch" data-v={s.v} x1={arX(s.t)} y1={ARX.Y0 - 2} x2={arX(s.t)} y2={arY(AR.S - 1) + ARX.BH + 2} />
        ))}
        {r.segs.map((g, i) => (
          <rect
            key={i}
            className={`arx__seg arx__seg--s${g.stale}${g.resumed ? ' arx__seg--resumed' : ''}`}
            data-slot={g.slot}
            data-req={g.req}
            data-version={g.version}
            x={Number((arX(g.t0) + 0.3).toFixed(2))}
            y={arY(g.slot)}
            width={Number((arX(g.t1) - arX(g.t0) - 0.6).toFixed(2))}
            height={ARX.BH}
            {...(g.resumed ? { 'data-hl': 'partial' } : g.stale > 0 ? { 'data-hl': 'stale' } : {})}
          />
        ))}
        {r.updates.map((u) => (
          <g key={u.k} className="arx__train" data-k={u.k} data-hl="util">
            <rect x={Number((arX(u.t0) + 0.3).toFixed(2))} y={arY(AR.S)} width={Number((arX(u.t1) - arX(u.t0) - 0.6).toFixed(2))} height={ARX.BH} />
            <text x={Number(((arX(u.t0) + arX(u.t1)) / 2).toFixed(2))} y={arY(AR.S) + 10} textAnchor="middle">
              {String(u.k)}
            </text>
          </g>
        ))}
        <line className="arx__axis" x1={ARX.X0} y1={yAxis} x2={ARX.X1} y2={yAxis} />
        {T_TICKS.map((t) => (
          <text key={t} className="arx__tick" x={arX(t)} y={yAxis + 10} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <line className="arx__switch" x1={ARX.X0} y1={ARX.H - 11} x2={ARX.X0} y2={ARX.H - 3} />
        <text className="arx__name" x={ARX.X0 + 5} y={ARX.H - 4}>
          生成端换上新的权重
        </text>
        <text className="arx__tick" x={ARX.X1} y={ARX.H - 4} textAnchor="end">
          时间（格）
        </text>
      </Board>
      <div className="arx__read">
        <p className="arx__row-read" data-hl="util">
          {'6 次更新用了 '}
          <b data-v="T">{`${r.T} 格`}</b>
          {'；生成端的利用率（4 个槽在写回答的格数占比） '}
          <b data-v="util">{arPct(r.util)}</b>
          {'，训练端 '}
          <b data-v="train">{arPct(r.trainUtil)}</b>
        </p>
        <p className="arx__row-read" data-hl="stale">
          {'数据过时的程度（版本差）：按回答最旧的一段，平均 '}
          <b data-v="stale-mean">{arFmt(r.staleMean)}</b>
          {'、最大 '}
          <b data-v="stale-max">{String(r.staleMax)}</b>
          {'；按 token 平均 '}
          <b data-v="stale-tok">{arFmt(r.tokStaleMean)}</b>
        </p>
        <p className="arx__row-read" data-hl="partial">
          {'写到一半换了权重的回答：'}
          <b data-v="cross">{`${r.cross} / ${AR.K * AR.B}`}</b>
        </p>
        <p className="arx__row-read" data-hl="admit">
          {'放行：第 j 个请求（j 从 0 数）要 ⌊j/4⌋ ≤ v + η 才开始，v 是生成端的权重版本；现在 '}
          <b data-v="eta">{`η = ${eta}`}</b>
        </p>
      </div>
    </div>
  );
}

export default function AsyncExplorer() {
  return (
    <Explorable
      label="4 个生成槽和训练端的时间线：切换长尾、拖动 η、打开 partial rollout，看用时、利用率、版本差和换了权重的回答数"
      params={[
        { key: 'tail', label: '长尾', min: 0, max: AR_TAILS.length - 1, initial: 1, format: (v) => AR_TAIL_LABEL[AR_TAILS[v]] },
        { key: 'eta', label: 'η（最多落后几个版本）', min: AR_ETA.MIN, max: AR_ETA.MAX, initial: AR_ETA.INIT, format: (v) => String(v) },
        { key: 'partial', label: 'partial rollout', min: 0, max: 1, initial: 0, format: (v) => (v ? '开' : '关') },
      ]}
    >
      {({ tail, eta, partial }) => (
        <>
          <AsyncPlot tail={AR_TAILS[tail]} eta={eta} partial={partial === 1} />
          <p className="arx__note">{`24 个请求按编号依次放进空闲的槽，每 4 个是一次更新的 batch；一个槽每格写一个长度单位，三种长尾的平均长度都是 4。一次更新占训练端 3 格；训练端空着、第 k 个 batch 也写完了，才用版本 k − 1 的权重开始第 k 次更新，得到版本 k。版本差是消费这条数据的那次更新用的版本减去写它时的版本。partial rollout 关时，新版本到了先不放新请求，等槽里的回答用旧权重写完再换；开时马上换，写到一半的回答接着用新权重写。权重同步和重算 KV cache 的时间都不算。示意。`}</p>
        </>
      )}
    </Explorable>
  );
}
