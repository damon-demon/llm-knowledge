import { QK_COS, QK_D, qkDemo, QX, type QkRow } from '../../lib/qk-norm-demo';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const ROWS = [
  { key: 'plain', name: '标准', base: QX.BASE1 },
  { key: 'norm', name: 'QK-norm', base: QX.BASE2 },
] as const;

function Readout({ name, k, r, note }: { name: string; k: string; r: QkRow; note?: string }) {
  return (
    <p data-qkx={k}>
      {name}：熵 <b data-v="h">{r.entropy.toFixed(3)}</b> nat · 最大权重 <b data-v="max">{r.max.toFixed(3)}</b> · 最大 logit <b data-v="logit">{r.maxLogit.toFixed(2)}</b>
      {note}
    </p>
  );
}

interface Props {
  /** query 和 key 的范数之积 ‖q‖·‖k‖ */
  normProduct: number;
}

/**
 * 一个 query 对 8 个 key 的 attention 权重（柱高）：上排是标准 attention，下排是 QK-norm。
 * 两排的夹角余弦完全相同，只有 logit 的尺度不同。联动 key：norm（QK-norm 那一排柱子）。
 */
export function QkNormBars({ normProduct }: Props) {
  const d = qkDemo(normProduct);
  const rows = { plain: d.plain, norm: d.normed };
  return (
    <div className="qkx" data-np={normProduct}>
      <Board width={QX.W} height={QX.H} label={`‖q‖·‖k‖ = ${normProduct} 时，标准 attention 和 QK-norm 对 8 个 key 的权重`}>
        {ROWS.map((row) => (
          <g key={row.key} className={`qkx__row qkx__row--${row.key}`}>
            <text className="qkx__name" x={QX.X0 - 10} y={row.base - QX.MAXH / 2} textAnchor="end" dominantBaseline="central">
              {row.name}
            </text>
            <line className="qkx__axis" x1={QX.X0 - 4} y1={row.base} x2={QX.X0 + QX.STEP * QK_COS.length - QX.STEP + QX.BAR + 4} y2={row.base} />
            {rows[row.key].weights.map((w, j) => {
              const h = Number((w * QX.MAXH).toFixed(2));
              return (
                <rect
                  key={j}
                  className="qkx__bar"
                  data-j={j}
                  data-w={Number(w.toFixed(3))}
                  x={QX.X0 + j * QX.STEP}
                  y={Number((row.base - h).toFixed(2))}
                  width={QX.BAR}
                  height={h}
                  data-hl={row.key === 'norm' ? 'norm' : undefined}
                />
              );
            })}
          </g>
        ))}
        {QK_COS.map((c, j) => (
          <text key={j} className="qkx__cos" x={QX.X0 + j * QX.STEP + QX.BAR / 2} y={QX.H - 4} textAnchor="middle">
            {c.toFixed(2).replace('-', '−')}
          </text>
        ))}
        <text className="qkx__cos" x={QX.X0 - 10} y={QX.H - 4} textAnchor="end">
          cos θ
        </text>
      </Board>
      <div className="qkx__read mono">
        <Readout name="标准" k="plain" r={d.plain} />
        <Readout name="QK-norm" k="norm" r={d.normed} note={`（上限 √d = ${Math.sqrt(QK_D)}）`} />
      </div>
    </div>
  );
}

/** 拖动 ‖q‖·‖k‖，看标准 attention 的熵怎么塌缩，而 QK-norm 不受影响（qk-norm 页「图示」） */
export default function QkNormExplorer() {
  return (
    <Explorable
      label="QK-norm：拖动 query 和 key 的范数之积，比较标准 attention 和 QK-norm 的 softmax 熵与最大权重"
      params={[{ key: 'e', label: '‖q‖·‖k‖', min: 3, max: 10, initial: 6, format: (v) => String(2 ** v) }]}
    >
      {({ e }) => (
        <>
          <QkNormBars normProduct={2 ** e} />
          <p className="qkx__note">
            玩具设定：head 维度 d = 64，8 个 key 和 query 的夹角余弦固定（图下方的数）。标准 attention 的 logit 是 ‖q‖‖k‖ cos θ / √d；QK-norm 先把 q、k 各自做 RMSNorm（不带可学习的 scale），‖q‖ = ‖k‖ = √d，logit 就固定成 √d · cos θ。初始化时 ‖q‖‖k‖ ≈ d = 64，两排完全一样。
          </p>
        </>
      )}
    </Explorable>
  );
}
