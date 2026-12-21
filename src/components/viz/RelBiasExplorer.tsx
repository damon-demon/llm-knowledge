import {
  PB_BUCKETS,
  PB_H,
  PB_HEAD_INIT,
  PB_KEYS,
  PB_MAX_DIST,
  PB_METHOD_INIT,
  PB_METHODS,
  PB_T,
  PBX,
  pbBias,
  pbReadouts,
  pbWeights,
  pbxBar,
  pbxCol,
  pbxFill,
  pbxH,
  pbxMid,
  pbxRow,
  t5FirstDistance,
} from '../../lib/rel-bias';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const N = PB_T * PBX.C;
const K_TICKS = [0, 8, 16, 24, 31];
const W_TICKS = [0, 0.2, 0.4];
const TOP = Number((PBX.BY - 0.4 * PBX.SCALE).toFixed(2));
/** decoder 里距离 16 到 31 分到的几个桶各自最近的距离 */
const STARTS = [16, 17, 18, 19, 20, 21].map(t5FirstDistance);
const yW = (w: number) => Number((PBX.BY - pbxH(w)).toFixed(2));
/** 距离 k 的那一格的左边（柱子在格里居中） */
const slotX = (k: number) => Number((PBX.BX0 + k * PBX.BW).toFixed(2));

/**
 * 左边：32 × 32 的因果偏置矩阵（只画 j ≤ i），每格的填色比例是 e^(偏置)，框出最后一行；
 * 右边：最后一行在内容分数都一样时的权重，按距离 i − j 排，从距离 0 起把权重加起来，加到虚线左边那根柱子时第一次过半；T5 分桶时柱子下面的短线标出距离 16 到 31 分到的每个桶从哪个距离开始。
 * 联动 key：t5 / alibi（矩阵和第一行读数，T5 分桶时还有桶的短线，按开关的档 ↔ relative_position_bias.py 里 t5_bucket / alibi_bias 的 return）、
 * weight（柱子、虚线和第二行读数 ↔ causal_weights 的 return）、slopes（第三行读数 ↔ alibi_slopes 的 return）。
 */
export function BiasPlot({ method, h }: { method: number; h: number }) {
  const rd = pbReadouts(method, h);
  const w = pbWeights(method, h);
  const key = PB_KEYS[method];
  const halfX = slotX(rd.half + 1);
  const cells = [];
  for (let i = 0; i < PB_T; i++)
    for (let j = 0; j <= i; j++)
      cells.push(<rect key={`${i}-${j}`} className="pbx__cell" x={pbxCol(j)} y={pbxRow(i)} width={PBX.C} height={PBX.C} fillOpacity={pbxFill(pbBias(method, h, i, j))} />);
  return (
    <div className="pbx" data-method={method} data-h={h}>
      <Board
        width={PBX.W}
        height={PBX.H}
        label={`${rd.name}${method === 0 ? '（偏置是示意）' : ''}、第 ${h} 个头：最后一行内容分数都一样时，距离 0 的权重 ${rd.w0}，一半的权重落在距离 ${rd.half} 以内`}
      >
        <g className="pbx__mat" data-hl={key}>
          <rect className="pbx__hit" x={PBX.X0} y={PBX.Y0} width={N} height={N} />
          {cells}
          <rect className="pbx__frame" x={PBX.X0} y={PBX.Y0} width={N} height={N} />
        </g>
        <rect className="pbx__row" x={PBX.X0 - 1} y={pbxRow(PB_T - 1) - 0.5} width={N + 2} height={PBX.C + 1} />
        {[0, PB_T - 1].map((k) => (
          <g key={k}>
            <text className="pbx__tick" x={pbxCol(k) + PBX.C / 2} y={PBX.Y0 - 4} textAnchor="middle">
              {String(k)}
            </text>
            <text className="pbx__ytick" x={PBX.X0 - 4} y={pbxRow(k) + PBX.C / 2 + 3} textAnchor="end">
              {String(k)}
            </text>
          </g>
        ))}
        <text className="pbx__rowname" x={PBX.X0 + N / 2} y={PBX.Y0 - 4} textAnchor="middle">
          key 位置 j
        </text>
        <text className="pbx__rowname" x={PBX.X0 - 4} y={PBX.Y0 + N / 2 + 3} textAnchor="end">
          i
        </text>
        {W_TICKS.map((t) => (
          <g key={t}>
            <line className="pbx__grid" x1={PBX.BX0} y1={yW(t)} x2={PBX.BX0 + PB_T * PBX.BW} y2={yW(t)} />
            <text className="pbx__ytick" x={PBX.BX0 - 4} y={yW(t) + 3} textAnchor="end">
              {String(t)}
            </text>
          </g>
        ))}
        <g className="pbx__bars" data-hl="weight">
          <rect className="pbx__bhit" x={PBX.BX0} y={TOP} width={PB_T * PBX.BW} height={PBX.BY - TOP} />
          {w.map((x, k) => (
            <rect key={k} className="pbx__bar" data-k={k} x={pbxBar(k)} y={yW(x)} width={PBX.BAR} height={pbxH(x)} />
          ))}
          <line className="pbx__hitline" x1={halfX} y1={TOP} x2={halfX} y2={PBX.BY} />
          <line className="pbx__half" x1={halfX} y1={TOP} x2={halfX} y2={PBX.BY} />
          <text className="pbx__hlabel" x={Number((halfX + 2).toFixed(2))} y={Number((TOP - 4).toFixed(2))}>
            一半
          </text>
        </g>
        {method === 0 && (
          <g className="pbx__buckets" data-hl="t5">
            {STARTS.map((k) => (
              <line key={k} className="pbx__bstart" x1={slotX(k)} y1={Number((PBX.BY + 1).toFixed(2))} x2={slotX(k)} y2={Number((PBX.BY + 4).toFixed(2))} />
            ))}
          </g>
        )}
        {K_TICKS.map((k) => (
          <text key={k} className="pbx__tick" x={pbxMid(k)} y={PBX.TICK_Y} textAnchor="middle">
            {String(k)}
          </text>
        ))}
        <text className="pbx__rowname" x={PBX.BX0 + PB_T * PBX.BW} y={PBX.NAME_Y} textAnchor="end">
          距离 i − j
        </text>
        <text className="pbx__rowname" x={PBX.BX0} y={PBX.NAME_Y}>
          最后一行的权重
        </text>
      </Board>
      <div className="pbx__read">
        <p className="pbx__row-read" data-hl={key}>
          {method === 1 ? (
            <>
              {`ALiBi：第 ${h} 个头的斜率 mₕ = `}
              <b data-v="slope">{rd.slope}</b>
              {'，距离 31 处的偏置 '}
              <b data-v="far">{rd.far}</b>
            </>
          ) : (
            <>
              {'T5 分桶：距离 0 到 15 一个距离一个桶，16 到 31 只分到 '}
              <b data-v="wide">{`${rd.wide}\u00a0个桶`}</b>
              {'（第 16 到 21 号），偏置是示意'}
            </>
          )}
        </p>
        <p className="pbx__row-read" data-hl="weight">
          {'最后一行内容分数都一样时：距离 0 的权重 '}
          <b data-v="w0">{rd.w0}</b>
          {'，距离 31 的 '}
          <b data-v="w31">{rd.w31}</b>
          {'，一半的权重落在距离 '}
          <b data-v="half">{`≤\u00a0${rd.half}`}</b>
          {' 以内'}
        </p>
        <p className="pbx__row-read" data-hl="slopes">
          {`${PB_H} 个头的斜率是 1/2、1/4、…、1/256，后一个是前一个的一半`}
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：「方法」开关（T5 分桶、ALiBi）和第几个头；导出给单元测试核对 */
export const PB_PARAMS = [
  { key: 'm', label: '方法', min: 0, max: PB_METHODS.length - 1, initial: PB_METHOD_INIT, format: (v: number) => PB_METHODS[v] },
  { key: 'h', label: 'head h', min: 1, max: PB_H, initial: PB_HEAD_INIT, format: (v: number) => String(v) },
];

export default function RelBiasExplorer() {
  return (
    <Explorable label="T5 的分桶偏置和 ALiBi 的线性偏置：切换方法、拖动第几个头，看 32 × 32 的偏置矩阵、最后一行的权重随距离怎样变和读数" params={PB_PARAMS}>
      {({ m, h }) => (
        <>
          <BiasPlot method={m} h={h} />
          <p className="pbx__note">
            {`设定：${PB_T} 个位置、${PB_H} 个头的因果注意力。左边第 i 行是 query 位置 i、第 j 列是 key 位置 j，只画 j ≤ i；每格的填色比例是 e 的偏置次方，也就是内容分数相同时这个偏置把未归一化的权重乘上多少，0 不填、1 填满。ALiBi 的偏置是 −mₕ·(i − j)，第 h 个头的斜率 mₕ = 2^(−8h/H)，${PB_H} 个头时就是 2^(−h)，按这个设定精确算出。T5 照 transformers v5.27.1 里 decoder 的分桶（单向、${PB_BUCKETS} 个桶、最远 ${PB_MAX_DIST}）：距离 0 到 15 一个距离一个桶，往后按对数分桶，图里 16 到 31 落进第 16 到 21 号桶。T5 每个桶的偏置是学出来的，图里取 −mₕ 乘上这个桶里最近的距离，只是示意，看得出哪些距离共用一个偏置，不代表学出来的值。右边是框出的最后一行（i = 31）在内容分数都一样时的权重，按距离 i − j 排，从距离 0 起把权重加起来，加到虚线左边那根柱子时第一次过半；T5 分桶时柱子下面的短线是每个桶开始的距离（16、19、21、24、27、31），同一个桶里的柱子一样高。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
