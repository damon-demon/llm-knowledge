import { gateDemo, GH } from '../../lib/gate-demo';
import { Board } from './primitives/Board';
import { Heatmap } from './primitives/Heatmap';

const LABELS = ['1', '2', '3', '4', '5', '6'];

interface Props {
  /** true：SDPA 输出之后乘 head-wise sigmoid 门；false：标准 attention */
  gated: boolean;
}

/**
 * 一个 head 的 causal attention 热力图（行是 query，列是 key），首 token 那一列加框；右边一列条是每个 query 位置的门值。
 * 无门时条恒为满格（相当于门恒为 1）。联动 key：sink（首 token 列的框）、gate（有门时的门值条）。
 */
export default function GateHeatmap({ gated }: Props) {
  const p = gateDemo(gated);
  const step = GH.CELL + GH.GAP;
  const pct = Math.round(p.sink * 100);
  return (
    <div className="gh" data-gh={gated ? 'gated' : 'base'}>
      <Board width={GH.W} height={GH.H} label={gated ? `加输出门：首 token 平均拿到 ${pct}% 的权重；${p.gates!.length} 个位置的门值依次是 ${p.gates!.join('、')}` : `标准 attention：首 token 平均拿到 ${pct}% 的权重`} framed={false}>
        <text className="gh__head" x={GH.LEFT} y={12}>key →</text>
        <text className="gh__head" x={GH.BAR_X + GH.BAR_W / 2} y={12} textAnchor="middle">{gated ? '门值' : '无门'}</text>
        <Heatmap values={p.rows} x={GH.LEFT} y={GH.TOP} cell={GH.CELL} gap={GH.GAP} rowLabels={LABELS} colLabels={LABELS} focusCol={0} focusHl="sink" />
        {LABELS.map((_, i) => {
          const g = p.gates ? p.gates[i] : 1;
          const y = GH.TOP + i * step + 3;
          return (
            <g key={i} className={`gh__gate${p.gates ? '' : ' gh__gate--off'}`} data-g={g} data-hl={p.gates ? 'gate' : undefined}>
              <rect className="gh__track" x={GH.BAR_X} y={y} width={GH.BAR_W} height={GH.CELL - 6} rx={2} />
              <rect className="gh__fill" x={GH.BAR_X} y={y} width={Number((GH.BAR_W * g).toFixed(2))} height={GH.CELL - 6} rx={2} />
            </g>
          );
        })}
      </Board>
      <div className="gh__val mono">
        第 2–6 行给首 token 的平均权重 <b data-v="sink">{pct}%</b>
      </div>
    </div>
  );
}
