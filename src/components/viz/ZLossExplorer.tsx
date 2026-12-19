import {
  ZL_CZ,
  ZL_CZ_INIT,
  ZL_CZ_LABEL,
  ZL_LOGITS,
  ZL_SCALE_INIT,
  ZL_SCALES,
  ZL_SHIFT_INIT,
  ZL_SHIFTS,
  ZL_TARGET,
  ZLX,
  ZLX_TICKS,
  zlFix,
  zlRange,
  zlSci,
  zlShift,
  zlStats,
  zlxBar,
  zlxSlot,
  zlxX,
} from '../../lib/z-loss';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  /** 每个 logit 加的数 */
  c: number;
  /** 每个 logit 乘的数 */
  s: number;
  /** z-loss 的系数 */
  cz: number;
}

const BAR_W = 11;
/** log Z 的字离两边留这么远，免得出画板 */
const LABEL_PAD = 14;

/**
 * 上面是数轴：16 个 z′ = s·z + c 画成短竖线（主色是正确的 token），log Z 是一条警示色的窄条，外面套一个透明的宽条接指针（竖直的 line 宽度是 0，指针和 Playwright 的悬停都落不上）。
 * 下面两行条形是对每个 logit 的梯度：交叉熵的 softmax(z′) − y（刻度固定，各分量之和是 0）和 z-loss 的 2c_z·log Z·softmax(z′)（按本行最大的条形缩放）。
 * 联动 key：lse（log Z 的竖线和读数 ↔ training_stability.py 里 log_z 的 return）、ce（交叉熵那一行条形和读数 ↔ cross_entropy 的 return）、
 * zloss（z-loss 的读数 ↔ z_loss 的 return）、grad（z-loss 那一行条形和各分量之和的读数 ↔ z_loss_grad 的 return）、bf16（BF16 间距的读数 ↔ bf16_spacing 的 return）。
 */
export function ZLossPlot({ c, s, cz }: Props) {
  const st = zlStats(s, c, cz);
  const k = (ZL_CZ as readonly number[]).indexOf(cz);
  const lab = k >= 0 ? ZL_CZ_LABEL[k] : zlSci(cz);
  const zMax = Math.max(...st.zGrad.map(Math.abs));
  const xz = zlxX(st.logZ);
  const lx = Math.min(Math.max(xz, ZLX.X0 + LABEL_PAD), ZLX.X1 - LABEL_PAD);
  const order = ZL_LOGITS.map((_, j) => j).filter((j) => j !== ZL_TARGET).concat(ZL_TARGET);
  const bars = (vals: number[], scale: number, base: number) =>
    vals.map((v, j) => {
      const b = zlxBar(v, scale, base);
      return <rect key={j} className={j === ZL_TARGET ? 'zlx__bar zlx__bar--y' : 'zlx__bar'} x={zlxSlot(j) - BAR_W / 2} y={b.y} width={BAR_W} height={b.h} />;
    });
  return (
    <div className="zlx" data-c={String(c)} data-s={s.toFixed(1)} data-cz={String(cz)}>
      <Board
        width={ZLX.W}
        height={ZLX.H}
        label={`c = ${zlShift(c)}、s = ${s.toFixed(1)}、c_z = ${lab}：log Z = ${zlFix(st.logZ, 2)}，交叉熵 ${zlFix(st.ce, 3)}，z-loss ${zlSci(st.zloss)}，BF16 在最大的 |z′| 处的间距 ${st.spacing}`}
      >
        <text className="zlx__name" x={ZLX.X0} y={12}>
          16 个 z′ = s·z + c（主色是正确的 token）和 log Z
        </text>
        <line className="zlx__axis" x1={ZLX.X0} y1={ZLX.AXIS} x2={ZLX.X1} y2={ZLX.AXIS} />
        {ZLX_TICKS.map((t) => (
          <g key={t}>
            <line className="zlx__axis" x1={zlxX(t)} y1={ZLX.AXIS} x2={zlxX(t)} y2={ZLX.AXIS + 3} />
            <text className="zlx__tick" x={zlxX(t)} y={ZLX.AXIS + 16} textAnchor="middle">
              {zlFix(t, 0)}
            </text>
          </g>
        ))}
        {order.map((j) => (
          <line
            key={j}
            className={j === ZL_TARGET ? 'zlx__tok zlx__tok--y' : 'zlx__tok'}
            x1={zlxX(st.z[j])}
            y1={ZLX.AXIS - 7}
            x2={zlxX(st.z[j])}
            y2={ZLX.AXIS + 7}
          />
        ))}
        <g className="zlx__logz" data-hl="lse">
          <rect className="zlx__hit" x={xz - 5} y={ZLX.AXIS - 14} width={10} height={21} />
          <rect className="zlx__lz" x={xz - 1} y={ZLX.AXIS - 14} width={2} height={21} />
          <text className="zlx__name" x={lx} y={ZLX.AXIS - 18} textAnchor="middle">
            log Z
          </text>
        </g>
        <text className="zlx__name" x={ZLX.X0} y={ZLX.ROW1 - ZLX.BAR - 6}>
          交叉熵的梯度 softmax − y（各分量之和是 0）
        </text>
        <g className="zlx__bars zlx__bars--ce" data-hl="ce">
          {bars(st.ceGrad, 1, ZLX.ROW1)}
        </g>
        <line className="zlx__axis" x1={ZLX.X0} y1={ZLX.ROW1} x2={ZLX.X1} y2={ZLX.ROW1} />
        <text className="zlx__name" x={ZLX.X0} y={ZLX.ROW2 - ZLX.BAR - 6}>
          z-loss 的梯度 2c_z·log Z·softmax（按本行最大的条形缩放）
        </text>
        <g className="zlx__bars zlx__bars--z" data-hl="grad">
          {bars(st.zGrad, zMax, ZLX.ROW2)}
        </g>
        <line className="zlx__axis" x1={ZLX.X0} y1={ZLX.ROW2} x2={ZLX.X1} y2={ZLX.ROW2} />
      </Board>
      <div className="zlx__read">
        <p className="zlx__row" data-hl="lse">
          {'log Z = '}
          <b data-v="logz">{zlFix(st.logZ, 2)}</b>
        </p>
        <p className="zlx__row" data-hl="ce">
          {'交叉熵 log Z − z′_y = '}
          <b data-v="ce">{zlFix(st.ce, 3)}</b>
        </p>
        <p className="zlx__row" data-hl="zloss">
          {'z-loss c_z·(log Z)² = '}
          <b data-v="zloss">{zlSci(st.zloss)}</b>
        </p>
        <p className="zlx__row" data-hl="grad">
          {'z-loss 的梯度各分量之和 2c_z·log Z = '}
          <b data-v="gsum">{zlSci(st.zGradSum)}</b>
        </p>
        <p className="zlx__row" data-hl="bf16">
          {'最大的 |z′| 是 '}
          <b data-v="maxabs">{zlFix(st.maxAbs, 2)}</b>
          {'，在 '}
          <b data-v="range">{zlRange(st.e)}</b>
          {' 里，BF16 相邻两个数差 '}
          <b data-v="spacing">{String(st.spacing)}</b>
        </p>
      </div>
    </div>
  );
}

export default function ZLossExplorer() {
  return (
    <Explorable
      label="logit 的平移、缩放和 z-loss 的系数：拖动 c、s 和 c_z，看 log Z、交叉熵、z-loss 和两者的梯度怎样变，以及 BF16 在最大的 logit 处能分辨多细"
      params={[
        { key: 'c', label: 'c（每个 logit 加的数）', min: 0, max: ZL_SHIFTS.length - 1, initial: ZL_SHIFT_INIT, format: (v) => zlShift(ZL_SHIFTS[v]) },
        { key: 's', label: 's（每个 logit 乘的数）', min: 0, max: ZL_SCALES.length - 1, initial: ZL_SCALE_INIT, format: (v) => ZL_SCALES[v].toFixed(1) },
        { key: 'cz', label: 'c_z（z-loss 的系数）', min: 0, max: ZL_CZ.length - 1, initial: ZL_CZ_INIT, format: (v) => ZL_CZ_LABEL[v] },
      ]}
    >
      {({ c, s, cz }) => (
        <>
          <ZLossPlot c={ZL_SHIFTS[c]} s={ZL_SCALES[s]} cz={ZL_CZ[cz]} />
          <p className="zlx__note">{`玩具词表有 16 个 token，z 是一组固定的 logit，图里是 z′ = s·z + c，正确的 token 是 z 最大的那个。每个 logit 加同一个数时 softmax 和交叉熵都不变，只有 log Z 跟着移；乘一个数会让 softmax 变尖或变平。条形朝上表示梯度下降会把那个 logit 往下压。x 是正规数、|x| 在 [2^e, 2^(e+1)) 里时 BF16 相邻两个数差 2^(e−7)。示意。`}</p>
        </>
      )}
    </Explorable>
  );
}
