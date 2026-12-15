import { DEPTH_L, DM, MHC_POW, MIX_NAME, attnResMatrix, colSums, fmt2, mhcMatrix, mhcProduct, residualMatrix, rowSum, sigma2, type MixKind } from '../../lib/depth-mix';
import { Board } from './primitives/Board';
import { Heatmap } from './primitives/Heatmap';

interface Props {
  kind: MixKind;
}

const DEPTH_ROWS = Array.from({ length: DEPTH_L }, (_, r) => String(r + 1));
const DEPTH_COLS = ['v₀', ...Array.from({ length: DEPTH_L - 1 }, (_, j) => String(j + 1))];
const STREAMS = ['1', '2', '3', '4'];

const WHAT: Record<MixKind, string> = {
  residual: '第 l 层的输入是嵌入和之前每层输出之和，权重都是 1',
  mhc: '4 条残差流之间的混合矩阵：行和、列和都是 1',
  attnres: '第 l 层的输入是之前各层输出的 softmax 加权和',
};

/**
 * 三种残差连接的混合权重（Compare 面板，静态）。颜色越深，权重越大。
 * 标准残差、AttnRes：6×6 的深度矩阵（行是第 l 层，列是来源 i，虚线格是还不存在的层）；mHC：一层的 H_res 和连乘 6 次的结果。
 * 联动 key：ds（mHC 的两个矩阵，对应 sinkhorn 的两行）、depth（AttnRes 的矩阵，对应 softmax 那一行）。
 */
export default function DepthMix({ kind }: Props) {
  if (kind === 'mhc') {
    const h = mhcMatrix();
    const p = mhcProduct();
    const s1 = sigma2(h);
    const s6 = sigma2(p);
    const sums = [...h.map((row) => rowSum(row)), ...colSums(h)];
    const sumOk = sums.every((v) => Math.abs(v - 1) < 5e-4);
    return (
      <div className="dm" data-dm={kind}>
        <Board width={DM.W} height={DM.H} label={`${MIX_NAME[kind]}：${WHAT[kind]}；连乘 ${MHC_POW} 次以后仍是双随机矩阵，更接近平均`} framed={false}>
          <text className="dm__title" x={DM.MX1 + 37} y={DM.MY - 18} textAnchor="middle">一层的 H_res</text>
          <text className="dm__title" x={DM.MX2 + 37} y={DM.MY - 18} textAnchor="middle">连乘 {MHC_POW} 层</text>
          <Heatmap values={h} x={DM.MX1} y={DM.MY} cell={DM.MCELL} gap={DM.GAP} hl="ds" colLabels={STREAMS} rowLabels={STREAMS} />
          <Heatmap values={p} x={DM.MX2} y={DM.MY} cell={DM.MCELL} gap={DM.GAP} hl="ds" colLabels={STREAMS} />
          <text className="dm__axis" x={DM.W / 2} y={DM.MY + 4 * (DM.MCELL + DM.GAP) + 14} textAnchor="middle">行、列都是 4 条残差流</text>
        </Board>
        <p className="dm__val mono">
          行和、列和 <b data-v="sums">{sumOk ? '都是 1' : '不是 1'}</b> · σ₂ <b data-v="s1">{fmt2(s1)}</b> → 连乘后 <b data-v="s6">{fmt2(s6)}</b>
        </p>
      </div>
    );
  }
  const m = kind === 'residual' ? residualMatrix() : attnResMatrix();
  const sums = m.map((row) => rowSum(row));
  const rows = kind === 'residual' ? sums.join(' ') : sums.every((v) => Math.abs(v - 1) < 1e-9) ? '都是 1' : sums.map(fmt2).join(' ');
  return (
    <div className="dm" data-dm={kind}>
      <Board width={DM.W} height={DM.H} label={`${MIX_NAME[kind]}：${WHAT[kind]}`} framed={false}>
        <text className="dm__axis" x={DM.X + (DEPTH_L * (DM.CELL + DM.GAP)) / 2} y={DM.Y - 16} textAnchor="middle">来源 i（v₀ 是 token 嵌入）</text>
        <text className="dm__axis" x={8} y={DM.Y + (DEPTH_L * (DM.CELL + DM.GAP)) / 2} textAnchor="middle" transform={`rotate(-90 8 ${DM.Y + (DEPTH_L * (DM.CELL + DM.GAP)) / 2})`}>
          第 l 层
        </text>
        <Heatmap values={m} x={DM.X} y={DM.Y} cell={DM.CELL} gap={DM.GAP} hl={kind === 'attnres' ? 'depth' : undefined} rowLabels={DEPTH_ROWS} colLabels={DEPTH_COLS} />
      </Board>
      <p className="dm__val mono">
        每行之和 <b data-v="rows">{rows}</b>
      </p>
    </div>
  );
}
