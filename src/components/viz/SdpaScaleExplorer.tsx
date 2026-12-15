import { sdpaDemo, SX, SX_SIZE, type SdpaPanel } from '../../lib/sdpa-demo';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';
import { Heatmap } from './primitives/Heatmap';

const LABELS = ['1', '2', '3', '4', '5', '6'];

function Readout({ name, p, k }: { name: string; p: SdpaPanel; k: 'raw' | 'scaled' }) {
  return (
    <p data-sdpax={k}>
      {name}：平均最大权重 <b data-v="max">{p.meanMax.toFixed(3)}</b> · 平均熵 <b data-v="h">{p.meanEntropy.toFixed(3)}</b> nat
    </p>
  );
}

interface Props {
  /** 每个 head 的维度 d_k */
  dk: number;
}

/**
 * 同一组 q·k，不缩放（左）和除以 √d_k（右）之后的 causal attention。行是 query，列是 key；
 * 灰色虚线格是 causal mask 遮掉的未来位置。联动 key：scale（右图，缩放之后的权重）、mask（被遮掉的格子）。
 */
export function SdpaHeatmaps({ dk }: Props) {
  const { raw, scaled } = sdpaDemo(dk);
  const cx = (x: number) => x + SX_SIZE / 2;
  return (
    <div className="sdpax" data-dk={dk}>
      <Board width={SX.W} height={SX.H} label={`d_k = ${dk} 时，不缩放和除以 √d_k 的 causal attention 权重`}>
        <text className="sdpax__title" x={cx(SX.LEFT)} y={10} textAnchor="middle">不缩放</text>
        <text className="sdpax__formula" x={cx(SX.LEFT)} y={22} textAnchor="middle">softmax(q·k)</text>
        <text className="sdpax__title" x={cx(SX.RIGHT)} y={10} textAnchor="middle">除以 √d_k</text>
        <text className="sdpax__formula" x={cx(SX.RIGHT)} y={22} textAnchor="middle">softmax(q·k / √d_k)</text>
        <Heatmap values={raw.rows} x={SX.LEFT} y={SX.TOP} cell={SX.CELL} gap={SX.GAP} maskHl="mask" rowLabels={LABELS} />
        <Heatmap values={scaled.rows} x={SX.RIGHT} y={SX.TOP} cell={SX.CELL} gap={SX.GAP} hl="scale" maskHl="mask" />
      </Board>
      <div className="sdpax__read mono">
        <Readout name="不缩放" p={raw} k="raw" />
        <Readout name="缩放" p={scaled} k="scaled" />
        <p data-sdpax="std">
          不缩放时 logit 的标准差 ≈ √d_k = <b>{Number(Math.sqrt(dk).toFixed(1))}</b>
        </p>
      </div>
    </div>
  );
}

/** 拖动 head 维度 d_k，看不缩放的 softmax 怎么饱和（attention-basics 页「图示」） */
export default function SdpaScaleExplorer() {
  return (
    <Explorable
      label="缩放点积 attention：拖动 head 维度 d_k，比较不缩放和除以 √d_k 时 softmax 的饱和程度"
      params={[{ key: 'e', label: 'head 维度 d_k', min: 0, max: 10, initial: 6, format: (v) => String(2 ** v) }]}
    >
      {({ e }) => (
        <>
          <SdpaHeatmaps dk={2 ** e} />
          <p className="sdpax__note">
            玩具设定：6 个 token，右图的 logit 是一组固定的数（方差约 1），代表 q·k / √d_k；左图的 logit 是它们的 √d_k 倍，也就是不缩放时的 q·k。颜色越深，权重越大；第 1 行只能看自己，权重总是 1。
          </p>
        </>
      )}
    </Explorable>
  );
}
