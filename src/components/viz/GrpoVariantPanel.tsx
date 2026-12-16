import { GRV_LABEL, grvRows, type GrvKind } from '../../lib/grpo-variants';

interface Props {
  kind: GrvKind;
}

/**
 * 一种 GRPO 变体改了 GRPO 目标的哪几项（Compare 面板，静态，纯 HTML）。
 * 五行依次是基线、归一化、聚合、比值、clip；改掉的行用警示色的边框和文字，其余行照抄 GRPO 的写法。
 * 联动 key：base、std、agg、ratio、clip（每一行 ↔ 维度表的同名列 ↔ grpo_variants.py 里对应的行）。
 */
export default function GrpoVariantPanel({ kind }: Props) {
  const rows = grvRows(kind);
  const n = rows.filter((r) => r.diff).length;
  return (
    <div className="grv" data-grv={kind}>
      <ul className="grv__terms">
        {rows.map((r) => (
          <li key={r.term} className={r.diff ? 'grv__row grv__row--diff' : 'grv__row'} data-hl={r.term}>
            <span className="grv__k">{GRV_LABEL[r.term]}</span>
            <span className="grv__v">{r.text}</span>
          </li>
        ))}
      </ul>
      <div className="grv__count">
        {'和 GRPO 不同的 '}<b data-v="n">{n}</b>{' 项'}
      </div>
    </div>
  );
}
