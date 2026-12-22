import { BN_BATCHES, BN_INIT, BN_NOISES, BNX, bnCurve, bnLin, bnReadouts, bnSamples, bnSqrt, bnSteps, bnxL, bnxR, bnxYL, bnxYR, type BnCurve } from '../../lib/noise-scale';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

/** 横轴的第一个刻度（64）从框的左边往右写，不和纵轴最下面的「1」「1/8」压在一起 */
const X_TICKS: readonly number[] = [64, 256, 1024, 4096, 16384];
/** 左边纵轴标 1、2、4、16、64，网格线画在 2、4、16、64（2 是两条线在临界点相交的高度） */
const L_TICKS: readonly number[] = [1, 2, 4, 16, 64];
/** 右边纵轴标 1/8、1、2、8、64；1 是最优步长（实线），2 是它的两倍（虚线），网格线只画在 8 */
const R_TICKS: readonly (readonly [number, string])[] = [
  [0.125, '1/8'],
  [1, '1'],
  [2, '2'],
  [8, '8'],
  [64, '64'],
];
const LEFT: readonly BnCurve[] = ['steps', 'samples'];
const RIGHT: readonly BnCurve[] = ['lin', 'sqrt'];
const NAMES: Record<BnCurve, string> = { steps: '步数', samples: '样本数', lin: '线性规则', sqrt: '平方根规则' };
/** 图例：第一行讲左边（和两边都有的临界点、当前 B），第二行讲右边；每一对的左端 */
const KEY_X: Record<BnCurve | 'crit' | 'now' | 'opt' | 'twice', number> = { steps: 4, samples: 54, crit: 114, now: 194, lin: 4, sqrt: 74, opt: 154, twice: 224 };
const VAL: Record<BnCurve, (b: number, bn: number) => number> = { steps: bnSteps, samples: bnSamples, lin: bnLin, sqrt: bnSqrt };
const pts = (kind: BnCurve, bn: number) => {
  const left = LEFT.includes(kind);
  return bnCurve(kind, bn)
    .map(([b, v]) => (left ? `${bnxL(b)},${bnxYL(v)}` : `${bnxR(b)},${bnxYR(v)}`))
    .join(' ');
};

/**
 * 左边是到同一个 loss 时步数和样本数各是最少的几倍（1812.06162 的式 2.11，临界 batch 取成噪声尺度），右边是两条换 batch 的学习率规则给的学习率是 SGD 最优步长的几倍。
 * 联动 key：steps、samples、lin、sqrt 各是一条曲线和它上面当前 B 的点，crit 是左边两条线的交点（一个圈）和右边同一个 B 上的竖线；每个 key 还有一行读数。
 * 当前 B 的竖线、右边 1 倍和 2 倍的两条横线不在任何一组里。图例没有 key：每一对讲它那一组，点亮别的组时变淡；不在组里的三对点亮哪一组都变淡。
 * crit 最后画、只有左边的圈接指针：两条线的交点上指针落在 crit 上，右边的竖线不挡两条规则的曲线。
 */
export function NoiseScalePlot({ bi, ni }: { bi: number; ni: number }) {
  const rd = bnReadouts(bi, ni);
  const b = BN_BATCHES[bi];
  const bn = BN_NOISES[ni];
  const bottom = BNX.PY + BNX.PH;
  const dot = (kind: BnCurve) => {
    const v = VAL[kind](b, bn);
    return LEFT.includes(kind) ? <circle className={`bnx__dot bnx__dot--${kind}`} cx={bnxL(b)} cy={bnxYL(v)} r={2.5} /> : <circle className={`bnx__dot bnx__dot--${kind}`} cx={bnxR(b)} cy={bnxYR(v)} r={2.5} />;
  };
  return (
    <div className="bnx" data-b={b} data-n={bn}>
      <Board
        width={BNX.W}
        height={BNX.H}
        label={`batch ${b}、噪声尺度 ${bn}：步数是最少的 ${rd.steps} 倍，样本数是最少的 ${rd.samples} 倍；线性规则的学习率是最优步长的 ${rd.lin} 倍，平方根规则是 ${rd.sqrt} 倍`}
      >
        <text className="bnx__title" x={BNX.LX} y={BNX.PY - 6}>
          步数、样本数是最少的几倍
        </text>
        <text className="bnx__title" x={BNX.RX} y={BNX.PY - 6}>
          学习率是最优步长的几倍
        </text>
        <rect className="bnx__frame" x={BNX.LX} y={BNX.PY} width={BNX.LW} height={BNX.PH} />
        {L_TICKS.slice(1).map((t) => (
          <line key={`gl${t}`} className="bnx__grid" x1={BNX.LX} y1={bnxYL(t)} x2={BNX.LX + BNX.LW} y2={bnxYL(t)} />
        ))}
        <rect className="bnx__frame" x={BNX.RX} y={BNX.PY} width={BNX.RW} height={BNX.PH} />
        <line className="bnx__grid" x1={BNX.RX} y1={bnxYR(8)} x2={BNX.RX + BNX.RW} y2={bnxYR(8)} />
        <line className="bnx__opt" x1={BNX.RX} y1={bnxYR(1)} x2={BNX.RX + BNX.RW} y2={bnxYR(1)} />
        <line className="bnx__twice" x1={BNX.RX} y1={bnxYR(2)} x2={BNX.RX + BNX.RW} y2={bnxYR(2)} />
        {L_TICKS.map((t) => (
          <text key={`l${t}`} className="bnx__ytick" x={BNX.LX - 3} y={bnxYL(t) + 3} textAnchor="end">
            {`${t}`}
          </text>
        ))}
        {R_TICKS.map(([t, s]) => (
          <text key={`r${s}`} className="bnx__ytick" x={BNX.RX - 3} y={bnxYR(t) + 3} textAnchor="end">
            {s}
          </text>
        ))}
        {X_TICKS.map((t, i) => (
          <text key={`xl${t}`} className="bnx__tick" x={bnxL(t)} y={BNX.TICK_Y} textAnchor={i === 0 ? 'start' : 'middle'}>
            {`${t}`}
          </text>
        ))}
        {X_TICKS.map((t, i) => (
          <text key={`xr${t}`} className="bnx__tick" x={bnxR(t)} y={BNX.TICK_Y} textAnchor={i === 0 ? 'start' : 'middle'}>
            {`${t}`}
          </text>
        ))}
        <text className="bnx__tick" x={BNX.LX + BNX.LW / 2} y={BNX.NAME_Y} textAnchor="middle">
          batch B（对数刻度）
        </text>
        <text className="bnx__tick" x={BNX.RX + BNX.RW / 2} y={BNX.NAME_Y} textAnchor="middle">
          batch B（对数刻度）
        </text>
        <line className="bnx__now" x1={bnxL(b)} y1={BNX.PY} x2={bnxL(b)} y2={bottom} />
        <line className="bnx__now" x1={bnxR(b)} y1={BNX.PY} x2={bnxR(b)} y2={bottom} />
        {[...LEFT, ...RIGHT].map((k) => (
          <g key={k} className={`bnx__set bnx__set--${k}`} data-hl={k}>
            <polyline className="bnx__hitline" points={pts(k, bn)} />
            <polyline className={`bnx__curve bnx__curve--${k}`} points={pts(k, bn)} />
            {dot(k)}
          </g>
        ))}
        <g className="bnx__set bnx__set--crit" data-hl="crit">
          <line className="bnx__critline" x1={bnxR(bn)} y1={BNX.PY} x2={bnxR(bn)} y2={bottom} />
          <circle className="bnx__hitring" cx={bnxL(bn)} cy={bnxYL(2)} r={7} />
          <circle className="bnx__ring" cx={bnxL(bn)} cy={bnxYL(2)} r={4} />
        </g>
        <g className="bnx__key">
          {LEFT.map((k) => (
            <g key={k} className={`bnx__pair bnx__pair--${k}`}>
              <line className={`bnx__swatch bnx__curve bnx__curve--${k}`} x1={KEY_X[k]} y1={BNX.LEGEND_Y - 3} x2={KEY_X[k] + 12} y2={BNX.LEGEND_Y - 3} />
              <text className="bnx__name" x={KEY_X[k] + 16} y={BNX.LEGEND_Y}>
                {NAMES[k]}
              </text>
            </g>
          ))}
          <g className="bnx__pair bnx__pair--crit">
            <circle className="bnx__swatch bnx__ring" cx={KEY_X.crit + 6} cy={BNX.LEGEND_Y - 3} r={3} />
            <text className="bnx__name" x={KEY_X.crit + 16} y={BNX.LEGEND_Y}>
              临界 batch
            </text>
          </g>
          <g className="bnx__pair bnx__pair--now">
            <line className="bnx__swatch bnx__now" x1={KEY_X.now + 6} y1={BNX.LEGEND_Y - 7} x2={KEY_X.now + 6} y2={BNX.LEGEND_Y + 1} />
            <text className="bnx__name" x={KEY_X.now + 16} y={BNX.LEGEND_Y}>
              当前 B
            </text>
          </g>
          {RIGHT.map((k) => (
            <g key={k} className={`bnx__pair bnx__pair--${k}`}>
              <line className={`bnx__swatch bnx__curve bnx__curve--${k}`} x1={KEY_X[k]} y1={BNX.LEGEND_Y2 - 3} x2={KEY_X[k] + 12} y2={BNX.LEGEND_Y2 - 3} />
              <text className="bnx__name" x={KEY_X[k] + 16} y={BNX.LEGEND_Y2}>
                {NAMES[k]}
              </text>
            </g>
          ))}
          <g className="bnx__pair bnx__pair--opt">
            <line className="bnx__swatch bnx__opt" x1={KEY_X.opt} y1={BNX.LEGEND_Y2 - 3} x2={KEY_X.opt + 12} y2={BNX.LEGEND_Y2 - 3} />
            <text className="bnx__name" x={KEY_X.opt + 16} y={BNX.LEGEND_Y2}>
              最优步长
            </text>
          </g>
          <g className="bnx__pair bnx__pair--twice">
            <line className="bnx__swatch bnx__twice" x1={KEY_X.twice} y1={BNX.LEGEND_Y2 - 3} x2={KEY_X.twice + 12} y2={BNX.LEGEND_Y2 - 3} />
            <text className="bnx__name" x={KEY_X.twice + 16} y={BNX.LEGEND_Y2}>
              2 倍：loss 的期望不再下降
            </text>
          </g>
        </g>
      </Board>
      <div className="bnx__read">
        <p className="bnx__row-read" data-hl="steps">
          {'步数是最少步数的 '}
          <b data-v="steps">{rd.steps}</b>
          {'\u00a0倍'}
        </p>
        <p className="bnx__row-read" data-hl="samples">
          {'样本数是最少样本数的 '}
          <b data-v="samples">{rd.samples}</b>
          {'\u00a0倍'}
        </p>
        <p className="bnx__row-read" data-hl="crit">
          {'临界 batch：'}
          <b data-v="crit">{rd.crit}</b>
          {'（这里取成等于噪声尺度），B 等于它时步数、样本数都是最少的 2\u00a0倍'}
        </p>
        <p className="bnx__row-read" data-hl="lin">
          {'线性规则（从 B = 64 起，学习率乘上 B/64）：最优步长的 '}
          <b data-v="lin">{rd.lin}</b>
          {'\u00a0倍；B 超过 '}
          <b data-v="cross">{rd.cross}</b>
          {' 就过了 2\u00a0倍'}
        </p>
        <p className="bnx__row-read" data-hl="sqrt">
          {'平方根规则（学习率乘上 √(B/64)）：最优步长的 '}
          <b data-v="sqrt">{rd.sqrt}</b>
          {'\u00a0倍，B 等于噪声尺度时最低'}
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：batch B 和噪声尺度，都按档的序号；导出给单元测试核对 */
export const BN_PARAMS = [
  { key: 'b', label: 'batch B', min: 0, max: BN_BATCHES.length - 1, initial: BN_INIT.b, format: (v: number) => String(BN_BATCHES[v]) },
  { key: 'n', label: '噪声尺度', min: 0, max: BN_NOISES.length - 1, initial: BN_INIT.n, format: (v: number) => String(BN_NOISES[v]) },
];

export default function NoiseScaleExplorer() {
  return (
    <Explorable label="batch 和噪声尺度：拖动 batch、切换噪声尺度，看步数、样本数和两条学习率规则怎样变" params={BN_PARAMS}>
      {({ b, n }) => (
        <>
          <NoiseScalePlot bi={b} ni={n} />
          <p className="bnx__note">
            示意：1812.06162 的模型。到同一个 loss，batch 为 B 时的步数是最少步数的 1 + 噪声尺度/B 倍，样本数是最少样本数的 1 + B/噪声尺度 倍；论文的临界 batch 是最少样本数除以最少步数，噪声尺度在训练中不变时它正好等于噪声尺度，这里就取成相等（真实训练里噪声尺度通常随 loss 下降而变大，论文说临界 batch 约等于它在训练中适当的平均）。右边是 SGD 在二次近似下的一步：最优步长是 batch 无穷大时的 1/(1 + 噪声尺度/B)，两条规则都从 B = 64、学习率取那里的最优步长起放大 batch，竖的虚线在 B 等于噪声尺度（临界 batch）处；学习率是最优步长的 c 倍时，这一步 loss 期望的下降是最优的 c(2 − c)，过了 2 倍就不降反升。Adam 的最优学习率随 batch 涨得更慢，平方根规则是给 Adam 的（2205.10287），这张图只画 SGD。
          </p>
        </>
      )}
    </Explorable>
  );
}
