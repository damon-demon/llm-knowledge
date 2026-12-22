import { LS_DECAYS, LS_INIT, LS_KINDS, LS_NAMES, LS_NOISES, LS_T, LSX, lsCurveL, lsCurveR, lsDecayLabel, lsReadouts, lsxCut, lsxE, lsxL, lsxR, lsxY, type LsKind } from '../../lib/lr-schedule';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const X_TICKS: readonly number[] = [0, 500, 1000];
const L_TICKS: readonly (readonly [number, string])[] = [
  [0, '0'],
  [0.5, '0.5'],
  [1, '1'],
];
/** 右边纵轴只标 1、10⁻²、10⁻⁴，网格线画在 10⁻² 和 10⁻⁴ */
const R_TICKS: readonly (readonly [number, string])[] = [
  [0, '1'],
  [-2, '10⁻²'],
  [-4, '10⁻⁴'],
];
/** 先画的在下面：WSD 最后画，恒定段和常数重合时指针落在 WSD 上（右边的热区按 lsxCut 剪开，重合的点也归 WSD） */
const ORDER: readonly LsKind[] = ['const', 'cos', 'lin', 'wsd'];
/** 图例每一对的左端 */
const KEY_X: Record<LsKind, number> = { const: 4, cos: 56, wsd: 108, lin: 160 };
const left = (kind: LsKind, d: number) => lsCurveL(kind, d).map(([t, y]) => `${lsxL(t)},${lsxY(y)}`).join(' ');
const ptsR = (kind: LsKind, d: number, s2: number) => lsCurveR(kind, d, s2).map(([t, e]) => [lsxR(t), lsxE(e)] as const);
const right = (kind: LsKind, d: number, s2: number) => ptsR(kind, d, s2).map(([x, y]) => `${x},${y}`).join(' ');

/**
 * 左边是四种调度的学习率（按峰值归一化），右边是同一个二次函数上 loss 的期望（对数刻度，起点是 1）。两边的虚线是 WSD 开始衰减的那一步。
 * 联动 key：const、cos、wsd、lin，每个 key 是一种调度两边的两条线和它的一行读数（schedules.py 里各自的那一行也挂同一个 key，常数没有代码）。
 * 图例没有 key：每一对讲它那种调度，点亮别的调度时变淡；「WSD 开始衰减」不在任何一组里，点亮哪一组都变淡。
 * 右边几条 loss 曲线挨得比热区（12px）还近：右边的热区剪到竖直方向上离自己最近的那一块（lsxCut，剪切多边形的 id 是 lsx-cut-<key>，一页只放一张这个图），指针落在离它最近的那条线上。
 */
export function LrSchedulePlot({ di, si }: { di: number; si: number }) {
  const rd = lsReadouts(di, si);
  const d = LS_DECAYS[di];
  const s2 = LS_NOISES[si];
  const bottom = LSX.PY + LSX.PH;
  const cut = LS_T - d;
  const clip = lsxCut({ const: ptsR('const', d, s2), cos: ptsR('cos', d, s2), wsd: ptsR('wsd', d, s2), lin: ptsR('lin', d, s2) }, ORDER);
  const names = LS_KINDS.map((k) => `${LS_NAMES[k]}${/[A-Za-z0-9]$/.test(LS_NAMES[k]) ? ' ' : ''}是 ${rd.rows[k].loss}`).join('、');
  return (
    <div className="lsx" data-d={d} data-s={s2}>
      <Board width={LSX.W} height={LSX.H} label={`WSD 最后 ${d} 步衰减、噪声 σ² = ${s2}：1000 步以后 loss 的期望，${names}`}>
        <defs>
          {ORDER.map((k) => (
            <clipPath key={k} id={`lsx-cut-${k}`}>
              <polygon points={clip[k]} />
            </clipPath>
          ))}
        </defs>
        <text className="lsx__title" x={LSX.LX} y={LSX.PY - 6}>
          学习率（峰值是 1）
        </text>
        <text className="lsx__title" x={LSX.RX} y={LSX.PY - 6}>
          loss 的期望（对数刻度）
        </text>
        <rect className="lsx__frame" x={LSX.LX} y={LSX.PY} width={LSX.LW} height={LSX.PH} />
        <line className="lsx__grid" x1={LSX.LX} y1={lsxY(0.5)} x2={LSX.LX + LSX.LW} y2={lsxY(0.5)} />
        <rect className="lsx__frame" x={LSX.RX} y={LSX.PY} width={LSX.RW} height={LSX.PH} />
        {[-2, -4].map((e) => (
          <line key={e} className="lsx__grid" x1={LSX.RX} y1={lsxE(e)} x2={LSX.RX + LSX.RW} y2={lsxE(e)} />
        ))}
        {L_TICKS.map(([v, s]) => (
          <text key={`l${s}`} className="lsx__ytick" x={LSX.LX - 3} y={lsxY(v) + 3} textAnchor="end">
            {s}
          </text>
        ))}
        {R_TICKS.map(([e, s]) => (
          <text key={`r${s}`} className="lsx__ytick" x={LSX.RX - 3} y={lsxE(e) + 3} textAnchor="end">
            {s}
          </text>
        ))}
        {X_TICKS.map((t) => (
          <text key={`xl${t}`} className="lsx__tick" x={lsxL(t)} y={LSX.TICK_Y} textAnchor="middle">
            {`${t}`}
          </text>
        ))}
        {X_TICKS.map((t) => (
          <text key={`xr${t}`} className="lsx__tick" x={lsxR(t)} y={LSX.TICK_Y} textAnchor="middle">
            {`${t}`}
          </text>
        ))}
        <text className="lsx__tick" x={LSX.LX + LSX.LW / 2} y={LSX.NAME_Y} textAnchor="middle">
          步数 t
        </text>
        <text className="lsx__tick" x={LSX.RX + LSX.RW / 2} y={LSX.NAME_Y} textAnchor="middle">
          步数 t
        </text>
        <line className="lsx__guide" x1={lsxL(cut)} y1={LSX.PY} x2={lsxL(cut)} y2={bottom} />
        <line className="lsx__guide" x1={lsxR(cut)} y1={LSX.PY} x2={lsxR(cut)} y2={bottom} />
        {ORDER.map((k) => (
          <g key={k} className={`lsx__sched lsx__sched--${k}`} data-hl={k}>
            <polyline className="lsx__hitline" points={left(k, d)} />
            <polyline className={`lsx__curve lsx__curve--${k}`} points={left(k, d)} />
            <polyline className="lsx__hitline" points={right(k, d, s2)} clipPath={`url(#lsx-cut-${k})`} />
            <polyline className={`lsx__curve lsx__curve--${k}`} points={right(k, d, s2)} />
          </g>
        ))}
        <g className="lsx__key">
          {LS_KINDS.map((k) => (
            <g key={k} className={`lsx__pair lsx__pair--${k}`}>
              <line className={`lsx__swatch lsx__curve lsx__curve--${k}`} x1={KEY_X[k]} y1={LSX.LEGEND_Y - 3} x2={KEY_X[k] + 12} y2={LSX.LEGEND_Y - 3} />
              <text className="lsx__name" x={KEY_X[k] + 16} y={LSX.LEGEND_Y}>
                {LS_NAMES[k]}
              </text>
            </g>
          ))}
          <g className="lsx__pair lsx__pair--guide">
            <line className="lsx__swatch lsx__guide" x1={250} y1={LSX.LEGEND_Y - 7} x2={250} y2={LSX.LEGEND_Y + 1} />
            <text className="lsx__name" x={256} y={LSX.LEGEND_Y}>
              WSD 开始衰减
            </text>
          </g>
        </g>
      </Board>
      <div className="lsx__read">
        {LS_KINDS.map((k) => (
          <p key={k} className="lsx__row-read" data-hl={k}>
            {`${LS_NAMES[k]}：loss `}
            <b data-v={`${k}-loss`}>{rd.rows[k].loss}</b>
            {'（偏差 '}
            <b data-v={`${k}-bias`}>{rd.rows[k].bias}</b>
            {'，噪声 '}
            <b data-v={`${k}-noise`}>{rd.rows[k].noise}</b>
            {'），面积 '}
            <b data-v={`${k}-area`}>{rd.rows[k].area}</b>
          </p>
        ))}
      </div>
    </div>
  );
}

/** 两个滑块：WSD 的衰减段、梯度噪声，都按档的序号；导出给单元测试核对 */
export const LS_PARAMS = [
  { key: 'd', label: 'WSD 的衰减段', min: 0, max: LS_DECAYS.length - 1, initial: LS_INIT.d, format: lsDecayLabel },
  { key: 's', label: '梯度噪声 σ²', min: 0, max: LS_NOISES.length - 1, initial: LS_INIT.s, format: (v: number) => String(LS_NOISES[v]) },
];

export default function LrScheduleExplorer() {
  return (
    <Explorable label="学习率调度：拖动 WSD 的衰减段和梯度噪声，看四种调度的 loss 怎样变" params={LS_PARAMS}>
      {({ d, s }) => (
        <>
          <LrSchedulePlot di={d} si={s} />
          <p className="lsx__note">
            示意：一个 5 维的二次函数，曲率从 1/2 到 1/512（每个方向是上一个的 1/4，峰值学习率取 1），起点每个方向都是 1；每一步的梯度带零均值的噪声，方差是 σ² 乘上这个方向的曲率。右边是 loss 的期望除以起点的 loss，由均值和方差的递推精确算出，不是随机跑出来的；偏差是均值离最低点的那一部分，噪声是方差的那一部分，面积是学习率曲线下的面积（相当于用峰值学习率走了多少步）。四种调度都先线性预热 20 步（2%），余弦降到峰值的 10%，WSD 在最后 D 步线性降到 0，「线性降到 0」从预热结束起一直线性地降，一共 1000 步。四种调度的先后只在这个设定里成立。
          </p>
        </>
      )}
    </Explorable>
  );
}
