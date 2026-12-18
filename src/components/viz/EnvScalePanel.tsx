import { esPanel, type EsKind } from '../../lib/env-scaling';

interface Props {
  kind: EsKind;
}

/**
 * env-scaling 页 Compare 面板（静态，纯 HTML）：真实仓库、合成 bug、程序生成、自我出题各一个。
 * 每个面板上面两行是任务从哪来、怎样判分，下面几行是哪些题留下：留下的是主色的实线框，扔掉的是虚线框；
 * 自我出题那个面板下面是出题者拿到的奖励，奖励大于 0 的是实线框。
 * 联动 key：src（「任务」一行 ↔ 维度表「来源」一列 ↔ env_scaling.py 生成每一步运算的一行）、
 * verify（「判分」一行 ↔「verifier」一列 ↔ verify 比答案的一行）、
 * keep（前三个面板留下或扔掉的那几行 ↔ keep 里决定留不留的一行）、
 * learn（自我出题面板的奖励那几行 ↔ learnability 的一行）。
 */
export default function EnvScalePanel({ kind }: Props) {
  const p = esPanel(kind);
  const key = kind === 'self' ? 'learn' : 'keep';
  return (
    <div className="esp" data-esp={kind}>
      <p className="esp__line" data-hl="src">
        <span className="esp__k">任务</span>
        <span className="esp__v">{p.src}</span>
      </p>
      <p className="esp__line" data-hl="verify">
        <span className="esp__k">判分</span>
        <span className="esp__v">{p.verify}</span>
      </p>
      {p.rule && <p className="esp__rule">{p.rule}</p>}
      <ul className="esp__items">
        {p.items.map((it, i) => (
          <li key={i} className={`esp__item esp__item--${it.ok ? 'keep' : 'drop'}`} data-item={i} data-hl={key}>
            <span className={it.mono ? 'esp__what mono' : 'esp__what'}>{it.what}</span>
            <span className="esp__tag">{it.tag}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
