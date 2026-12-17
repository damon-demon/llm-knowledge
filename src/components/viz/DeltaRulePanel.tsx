import { cellX, cellY, columnHl, DK, DN, deltaState, DV, KEY_LABELS, readouts, VALUE_LABELS, type DeltaKind } from '../../lib/delta-toy';
import { Board } from './primitives/Board';

interface Props {
  kind: DeltaKind;
}

const LABEL: Record<DeltaKind, string> = {
  linear: '线性 attention：第二次写 k₁ 时新值叠加在旧值上，读 k₁ 得到 v₁ + v₁′',
  delta: 'DeltaNet：先擦掉 k₁ 处的旧值再写，读 k₁ 只得到 v₁′，k₂、k₃ 不受影响',
  gated: 'Gated DeltaNet：最后一步先把整个状态乘上 0.5 再做 delta rule，k₁ 处是 v₁′，k₂、k₃ 各剩一半',
  kda: 'KDA：最后一步的门按 key 通道是 1、1、0.25，只有 k₃ 衰减成 0.25，k₁ 处是 v₁′',
};

/**
 * deltanet-family 页 Compare 面板（静态）：同一个覆盖写玩具之后的状态 S（4 行 value × 3 列 key），格子的深浅是值。
 * 下面三行是读 k₁、k₂、k₃ 各得到什么（就是 S 的三列）。
 * 联动 key：erase（第 1 列和读 k₁ 那一行 ↔ deltanet_family.py 里 delta rule 先擦后写的一行）、decay（Gated DeltaNet 衰减的两列和对应的两行读数 ↔ 标量门的一行）、
 * channel（KDA 衰减的第 3 列和读 k₃ 那一行 ↔ 通道门的一行）。
 */
export default function DeltaRulePanel({ kind }: Props) {
  const S = deltaState(kind);
  const r = readouts(kind);
  return (
    <div className="dnx" data-dnx={kind}>
      <Board width={DN.W} height={DN.H} label={LABEL[kind]} framed={false}>
        {KEY_LABELS.map((l, j) => (
          <text key={`k${j}`} className="dnx__label" x={cellX(j) + DN.CELL / 2} y={DN.Y0 - 4} textAnchor="middle">
            {l}
          </text>
        ))}
        {VALUE_LABELS.map((l, i) => (
          <text key={`v${i}`} className="dnx__label" x={DN.X0 - 4} y={cellY(i) + DN.CELL / 2} textAnchor="end" dominantBaseline="central">
            {l}
          </text>
        ))}
        {Array.from({ length: DK }, (_, j) => (
          <g key={j} className="dnx__col" data-j={j} data-hl={columnHl(kind, j)}>
            {Array.from({ length: DV }, (_, i) => (
              <rect key={i} className="dnx__cell" data-i={i} data-j={j} data-w={Number(S[i][j].toFixed(3))} x={cellX(j)} y={cellY(i)} width={DN.CELL} height={DN.CELL} fillOpacity={Number(S[i][j].toFixed(3))} />
            ))}
          </g>
        ))}
      </Board>
      <div className="dnx__read mono">
        {r.map((v, j) => (
          <p key={j} className="dnx__row" data-hl={columnHl(kind, j)}>
            {`读 ${KEY_LABELS[j]}：`}
            <b data-v={`k${j + 1}`}>{v}</b>
          </p>
        ))}
      </div>
    </div>
  );
}
