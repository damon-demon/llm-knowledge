import { rfCodeParts, rfGpus, rfPanel, rfRuns, type RfKind } from '../../lib/rl-frameworks';

interface Props {
  kind: RfKind;
}

/**
 * rl-frameworks 页 Compare 面板（静态，纯 HTML）：verl、OpenRLHF、slime、AReaL 各一个。
 * 上面一排 8 张卡是默认的摆放：两色的卡是训练和生成分时共用，主色的只训练，灰色的只生成；
 * 下面四行是摆放、同步还是异步、过时的数据怎样限制、权重怎样同步，反引号里的是配置项；
 * 配置项连同紧挨着的括号和标点放在一个 span.rfp__c 里，整组换行；组里不在别处断开，
 * 配置名比一行还长时只在 `_`、`.`、`-`、`/` 后面的 <wbr> 断开（rfCodeParts）。
 * 联动 key：place（卡和「摆放」一行 ↔ 维度表「摆放」一列 ↔ rl_frameworks.py 共置一步的时间）、
 * async（「同步」「过时」两行 ↔「同步还是异步」一列 ↔ 分离时生成和训练重叠的一行）、
 * wsync（「权重」一行 ↔「权重同步」一列 ↔ 同步字节数的一行）。
 */
export default function RlFwPanel({ kind }: Props) {
  const p = rfPanel(kind);
  const gpus = rfGpus(p.train);
  return (
    <div className="rfp" data-rfp={kind}>
      <div className="rfp__place" data-hl="place" data-train={p.train}>
        <div className="rfp__gpus" aria-hidden="true">
          {gpus.map((g, i) => (
            <span key={i} className={`rfp__gpu rfp__gpu--${g}`} data-gpu={i} />
          ))}
        </div>
        <p className="rfp__cap">{p.gpuNote}</p>
      </div>
      {p.lines.map((l) => (
        <p key={l.k} className="rfp__line" data-hl={l.hl} data-k={l.k}>
          <span className="rfp__k">{l.k}</span>
          <span className="rfp__v">
            {rfRuns(l.v).map((r, j) =>
              typeof r === 'string' ? (
                <span key={j}>{r}</span>
              ) : (
                <span key={j} className="rfp__c">
                  {r.pre}
                  <code>{rfCodeParts(r.code).flatMap((f, i) => (i === 0 ? [f] : [<wbr key={i} />, f]))}</code>
                  {r.post}
                </span>
              ),
            )}
          </span>
        </p>
      ))}
    </div>
  );
}
