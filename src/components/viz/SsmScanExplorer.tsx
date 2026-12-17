import { aOf, crossBox, dOf, SS, SS_A, SS_D, SS_T, ssMask, ssMode, zoh } from '../../lib/ssm-scan';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';
import { Heatmap } from './primitives/Heatmap';

const LABELS = Array.from({ length: SS_T }, (_, t) => String(t + 1));
const f3 = (v: number) => v.toFixed(3);

interface Props {
  /** 状态矩阵 A（标量，负数） */
  A: number;
  /** 第 4 个 token 的步长 Δ */
  d4: number;
}

/**
 * 一个通道的选择性 SSM 的衰减 mask L（行是第几个状态 h_i，列是第几个输入 x_j），颜色越浓越接近 1；框住的是穿过第 4 个 token 的格子。
 * 联动 key：mask（L 的格子 ↔ selective_ssm.py 里算 L 的一行）、scan（外框和 L₈₁ 那一行读数 ↔ 递推的一行）、zoh（a₄、b̄₄ 那一行读数 ↔ ZOH 的一行）。
 * 外框不接鼠标（pointer-events: none），格子照常悬停；外框靠读数和代码行点亮。
 */
export function SsmScanPlot({ A, d4 }: Props) {
  const L = ssMask(A, d4);
  const { a, b } = zoh(d4, A);
  const box = crossBox();
  return (
    <div className="ssx" data-a={A} data-d4={d4}>
      <Board width={SS.W} height={SS.H} label={`A = ${A}、第 4 个 token 的 Δ = ${d4} 时的衰减 mask：第 i 行第 j 列是第 j 个输入在第 i 个状态里还剩多少，颜色越浓越接近 1`}>
        <Heatmap values={L} x={SS.X0} y={SS.Y0} cell={SS.CELL} gap={SS.GAP} hl="mask" rowLabels={LABELS} colLabels={LABELS} />
        <rect className="ssx__cross" data-hl="scan" x={box.x} y={box.y} width={box.w} height={box.h} rx={3} />
      </Board>
      <div className="ssx__read mono">
        <p className="ssx__row" data-hl="zoh">
          {'a₄ = exp(Δ₄·A) = '}
          <b data-v="a4">{f3(a)}</b>
          {'，b̄₄ = '}
          <b data-v="b4">{f3(b)}</b>
        </p>
        <p className="ssx__row" data-hl="scan">
          {'第 8 个状态里第 1 个输入还剩 L₈₁ = '}
          <b data-v="far">{f3(L[SS_T - 1][0]!)}</b>
        </p>
      </div>
      <p className="ssx__mode" data-v="mode">
        {ssMode(d4, a)}
      </p>
    </div>
  );
}

/** 拖动 A 和第 4 个 token 的 Δ，看选择性的步长怎样让状态记住、跳过或清掉（mamba-ssm 页「图示」） */
export default function SsmScanExplorer() {
  return (
    <Explorable
      label="一个通道的选择性 SSM：拖动 A 和第 4 个 token 的步长 Δ，看衰减 mask 和第 4 个 token 的输入权重怎么变"
      params={[
        { key: 'A', label: '状态矩阵 A', min: SS_A.min, max: SS_A.max, initial: SS_A.initial, format: (v) => `−${(v / 10).toFixed(1)}` },
        { key: 'd', label: '第 4 个 token 的 Δ', min: SS_D.min, max: SS_D.max, initial: SS_D.initial, format: (v) => (v / 4).toFixed(2) },
      ]}
    >
      {({ A, d }) => (
        <>
          <SsmScanPlot A={aOf(A)} d4={dOf(d)} />
          <p className="ssx__note">
            {`一个通道、状态维度 1，B = C = 1；除第 4 个 token 以外，每个 token 的 Δ 都是 0.5。第 i 行第 j 列是第 j 个输入在第 i 个状态里还剩多少（不算输入权重 b̄），等于第 j+1 到第 i 个 token 的 a 连乘，所以格子越往左下颜色越淡；框里是穿过第 4 个 token 的格子，都乘上了 a₄。示意：数按 ZOH 的公式精确算出。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
