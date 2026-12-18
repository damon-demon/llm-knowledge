import { VF_TASK, vfCounts, vfRows, type VfErr, type VfKind } from '../../lib/verifiers';

interface Props {
  kind: VfKind;
}

const TAG: Record<Exclude<VfErr, 'ok'>, string> = { miss: '漏判', fp: '误判', budget: '超时' };

/**
 * verifiers 页 Compare 面板（静态，纯 HTML）：规则匹配、单元测试、模型判定各四个例子，级联三行示意的错误率。
 * 每行上面是回答或程序，下面是「真值 → 判定」；漏判、误判的行带警示色的标签，超出步数预算的行带主色的标签。
 * 联动 key：miss（漏判的行、级联的漏判率 ↔ 维度表「漏判从哪来」一列 ↔ cascade_rates 里算漏判的一行）、
 * fp（误判的行、级联的误判率 ↔「误判从哪来」一列 ↔ 算误判的一行）、budget（超出步数的行 ↔「确定吗」一列 ↔ 数步数的 tracer 里判断超预算的一行）。
 */
export default function VerifierPanel({ kind }: Props) {
  const rows = vfRows(kind);
  const c = kind === 'cascade' ? null : vfCounts(kind);
  return (
    <div className="vfp" data-vfp={kind}>
      <p className="vfp__task">{VF_TASK[kind]}</p>
      <ul className="vfp__rows">
        {rows.map((r, i) => (
          <li key={i} className={`vfp__row vfp__row--${r.err}`} data-hl={r.err === 'ok' ? undefined : r.err}>
            <span className={kind === 'cascade' ? 'vfp__resp vfp__resp--text' : 'vfp__resp'}>{r.resp}</span>
            <span className="vfp__out">
              <span className="vfp__verdict">{kind === 'cascade' ? r.verdict : `${r.truth} → ${r.verdict}`}</span>
              {r.err !== 'ok' && <span className={`vfp__tag vfp__tag--${r.err}`}>{TAG[r.err]}</span>}
            </span>
          </li>
        ))}
      </ul>
      {c && (
        <p className="vfp__count">
          {'漏判 '}
          <b data-v="miss">{String(c.miss)}</b>
          {' 个，误判 '}
          <b data-v="fp">{String(c.fp)}</b>
          {' 个'}
        </p>
      )}
    </div>
  );
}
