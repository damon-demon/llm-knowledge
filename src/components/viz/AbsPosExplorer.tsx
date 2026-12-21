import {
  AP_BASE,
  AP_D,
  AP_DELTAS,
  AP_EPS,
  AP_KEYS,
  AP_M_INIT,
  AP_PROJ_INIT,
  AP_PROJ_NAMES,
  AP_ROWS,
  APX,
  apCurve,
  apPE,
  apReadouts,
  apxCol,
  apxFill,
  apxRow,
  apxX,
  apxY,
} from '../../lib/abs-position';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

/** 热图不随滑块变：位置 0 到 31 的编码，每格的填色比例 (值 + 1)/2 */
const HEAT = Array.from({ length: AP_ROWS }, (_, m) => apPE(m, AP_D, AP_BASE).map(apxFill));
const HEAT_W = AP_D * APX.CW;
const HEAT_H = AP_ROWS * APX.RH;
const ROW_TICKS = [0, 8, 16, 24, 31];
const COL_TICKS = [0, 8, 16, 24, 31];
const D_TICKS = [0, 16, 32, 48, 63];
const V_TICKS = [1, 0.5, 0];
const points = (c: number[]) => c.map((v, k) => `${apxX(k)},${apxY(v)}`).join(' ');

/**
 * 上面：位置 0 到 31 的 sinusoidal 编码的热图（一行一个位置、一列一维），框出第 m 行；
 * 下面：q_m 和 k_{m+Δ} 的余弦随 Δ 的曲线，实线是当前的 m，虚线是 m = 0，圆点是实线的最高点。
 * 联动 key：pe（热图和平方和的读数 ↔ absolute_position.py 里 sinusoidal 的 return）、
 * dot / proj（两条曲线、圆点和第一行读数，按开关的档 ↔ pe_cosine / projected_cosine 的 return）；第二行读数没有 key。
 */
export function PosPlot({ proj, m }: { proj: number; m: number }) {
  const rd = apReadouts(proj, m);
  const cur = apCurve(proj, m);
  const ref = apCurve(proj, 0);
  const key = AP_KEYS[proj];
  const rowY = apxRow(m);
  const xEnd = apxX(AP_DELTAS - 1);
  return (
    <div className="apx" data-proj={proj} data-m={m}>
      <Board
        width={APX.W}
        height={APX.H}
        label={`${rd.name}、m = ${m}：Δ = 0 处的余弦 ${rd.c0}，曲线最高点在 Δ = ${rd.top}，和 m = 0 的曲线最多相差 ${rd.gap}`}
      >
        <g className="apx__heat" data-hl="pe">
          <rect className="apx__hit" x={APX.X0} y={APX.HY} width={HEAT_W} height={HEAT_H} />
          {HEAT.flatMap((row, r) =>
            row.map((f, j) => <rect key={`${r}-${j}`} className="apx__cell" x={apxCol(j)} y={apxRow(r)} width={APX.CW} height={APX.RH} fillOpacity={f} />),
          )}
          <rect className="apx__frame" x={APX.X0} y={APX.HY} width={HEAT_W} height={HEAT_H} />
        </g>
        <rect className="apx__row" x={APX.X0 - 1} y={rowY - 0.5} width={HEAT_W + 2} height={APX.RH + 1} />
        <text className="apx__mlabel" x={APX.X0 + HEAT_W + 4} y={rowY + 4.5}>
          m
        </text>
        {ROW_TICKS.map((r) => (
          <text key={r} className="apx__ytick" x={APX.X0 - 4} y={apxRow(r) + 4.5} textAnchor="end">
            {String(r)}
          </text>
        ))}
        {COL_TICKS.map((j) => (
          <text key={j} className="apx__tick" x={apxCol(j) + APX.CW / 2} y={APX.HY - 4} textAnchor="middle">
            {String(j)}
          </text>
        ))}
        <text className="apx__rowname" x={APX.NAME_X} y={APX.HY + 50}>
          位置
        </text>
        <text className="apx__rowname" x={APX.NAME_X} y={APX.HY - 4}>
          维度
        </text>
        {V_TICKS.map((v) => (
          <g key={v}>
            <line className="apx__grid" x1={APX.X0} y1={apxY(v)} x2={xEnd} y2={apxY(v)} />
            <text className="apx__ytick" x={APX.X0 - 4} y={apxY(v) + 3} textAnchor="end">
              {String(v)}
            </text>
          </g>
        ))}
        <text className="apx__rowname" x={APX.NAME_X} y={APX.CY + 38}>
          余弦
        </text>
        {D_TICKS.map((k) => (
          <text key={k} className="apx__tick" x={apxX(k)} y={APX.TICK_Y} textAnchor="middle">
            {String(k)}
          </text>
        ))}
        <text className="apx__rowname" x={xEnd + 8} y={APX.TICK_Y}>
          Δ
        </text>
        <g className="apx__curves" data-hl={key}>
          <polyline className="apx__hitline" points={points(ref)} />
          <polyline className="apx__hitline" points={points(cur)} />
          <polyline className="apx__line apx__line--ref" points={points(ref)} />
          <polyline className="apx__line" points={points(cur)} />
          <circle className="apx__top" cx={apxX(rd.top)} cy={apxY(cur[rd.top])} r={2.5} />
        </g>
        <g className="apx__key">
          <line className="apx__swatch apx__line" x1={4} y1={APX.LEGEND_Y - 3} x2={16} y2={APX.LEGEND_Y - 3} />
          <text className="apx__name" x={20} y={APX.LEGEND_Y}>
            位置 m 的曲线
          </text>
          <line className="apx__swatch apx__line apx__line--ref" x1={110} y1={APX.LEGEND_Y - 3} x2={122} y2={APX.LEGEND_Y - 3} />
          <text className="apx__name" x={126} y={APX.LEGEND_Y}>
            m = 0 的曲线
          </text>
          <circle className="apx__swatch apx__top" cx={214} cy={APX.LEGEND_Y - 3} r={2.5} />
          <text className="apx__name" x={220} y={APX.LEGEND_Y}>
            实线的最高点
          </text>
        </g>
      </Board>
      <div className="apx__read">
        <p className="apx__row-read" data-hl={key}>
          {`${rd.name}：Δ = 0（同一个位置）的余弦 `}
          <b data-v="c0">{rd.c0}</b>
          {'，实线最高点在 '}
          <b data-v="top">{`Δ\u00a0=\u00a0${rd.top}`}</b>
        </p>
        <p className="apx__row-read">
          {'和 m = 0 的曲线（虚线）最多相差 '}
          <b data-v="gap">{rd.gap}</b>
        </p>
        <p className="apx__row-read" data-hl="pe">
          {`框出的第 ${m} 行：${AP_D} 个数的平方和 `}
          <b data-v="sq">{rd.sq}</b>
          {'（每一对 sin² + cos² = 1）'}
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：位置 m 和「投影」开关（不投影、随机投影）；导出给单元测试核对 */
export const AP_PARAMS = [
  { key: 'm', label: '位置 m', min: 0, max: AP_ROWS - 1, initial: AP_M_INIT, format: (v: number) => String(v) },
  { key: 'p', label: '投影', min: 0, max: AP_PROJ_NAMES.length - 1, initial: AP_PROJ_INIT, format: (v: number) => AP_PROJ_NAMES[v] },
];

export default function AbsPosExplorer() {
  return (
    <Explorable label="sinusoidal 位置编码和两个位置的余弦：拖动位置 m、打开或关上随机投影，看热图里框出的那一行、余弦随偏移 Δ 的曲线和读数" params={AP_PARAMS}>
      {({ m, p }) => (
        <>
          <PosPlot proj={p} m={m} />
          <p className="apx__note">
            {`设定：嵌入 d = ${AP_D} 维（${AP_D / 2} 对），base b = 10⁴。上面的热图是位置 0 到 ${AP_ROWS - 1} 的 sinusoidal 编码，一行一个位置、一列一维：第 2i 维是 sin(m·ωᵢ)，第 2i + 1 维是 cos(m·ωᵢ)，ωᵢ = b^(−2i/d)。每格的填色比例是 (值 + 1)/2，−1 不填、+1 填满；左边几列随位置变得快，右边几列在这 ${AP_ROWS} 个位置里几乎不变。下面是 q 和 k 的余弦随偏移 Δ（0 到 ${AP_DELTAS - 1}）的曲线，q 取自位置 m、k 取自位置 m + Δ，实线是当前的 m，虚线是 m = 0。「不投影」时 q、k 就是两个位置的编码，余弦等于 cos(Δ·ωᵢ) 对 ${AP_D / 2} 对的平均，只看 Δ，拖动 m 时实线一直和虚线重合。「随机投影」时 q、k 各乘上 W_Q、W_K，这两个矩阵是单位阵加上 ${AP_EPS} 乘上 [−1, 1) 里的随机数（固定种子，示意，不是训练出来的矩阵）：m 不是 0 时实线离开虚线，Δ = 0 处的余弦也不到 1。热图和不投影的曲线按这个设定精确算出，随机投影的曲线只是示意。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
