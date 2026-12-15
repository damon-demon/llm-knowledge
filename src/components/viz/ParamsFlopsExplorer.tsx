import { countParams, fmtYi, pct1 } from '../../lib/param-count';
import { PF_D, PF_FFN, PF_KV, PF_V, fmtK, fmtSci, pfConfig, trainFlopsPerToken } from '../../lib/train-flops';
import { Explorable } from './Explorable';

interface Row {
  key: string;
  name: string;
  value: number;
  /** 联动 key：和「手撕」里 params_flops.py 的代码行对应 */
  hl?: string;
}

function Bars({ rows, total, unit }: { rows: Row[]; total: number; unit: (v: number) => string }) {
  return (
    <>
      {rows.map((r) => (
        <div className="pfx__row" data-pfx={r.key} data-hl={r.hl} key={r.key}>
          <span className="pfx__name">{r.name}</span>
          <span className="pfx__bar">
            <span className="pfx__fill" style={{ width: `${(r.value / total) * 100}%` }} />
          </span>
          <span className="pfx__val mono">
            {unit(r.value)} · {pct1(r.value / total)}
          </span>
        </div>
      ))}
    </>
  );
}

/** 拖动模型配置和序列长度，看参数分在哪里、每个 token 的训练 FLOPs 里 attention 占多少；默认值是 Llama 3 8B */
export default function ParamsFlopsExplorer() {
  return (
    <Explorable
      label="参数量和每个 token 的训练 FLOPs 随模型配置和序列长度变化"
      params={[
        { key: 'd', label: 'hidden 维度 d', min: 0, max: PF_D.length - 1, initial: 2, format: (v) => String(PF_D[v]) },
        { key: 'layers', label: '层数 L', min: 8, max: 80, step: 8, initial: 32 },
        { key: 'v', label: '词表 V', min: 0, max: PF_V.length - 1, initial: 2, format: (v) => String(PF_V[v]) },
        { key: 'kv', label: 'KV head', min: 0, max: PF_KV.length - 1, initial: 1, format: (v) => PF_KV[v] },
        { key: 'ffn', label: 'FFN', min: 0, max: PF_FFN.length - 1, initial: 2, format: (v) => PF_FFN[v] },
        { key: 't', label: '序列长度 T', min: 10, max: 17, initial: 13, format: fmtK },
      ]}
    >
      {({ d, layers, v, kv, ffn, t }) => {
        const c = pfConfig({ d, layers, v, kv, ffn });
        const p = countParams(c);
        const f = trainFlopsPerToken(c, 2 ** t);
        const params: Row[] = [
          { key: 'we', name: '输入嵌入 W_E', value: p.embed, hl: 'embed' },
          { key: 'attn', name: 'attention', value: p.attn, hl: 'attn' },
          { key: 'ffn', name: 'FFN', value: p.ffn, hl: 'ffn' },
          { key: 'wu', name: '输出矩阵 W_U', value: p.head, hl: 'embed' },
        ];
        const flops: Row[] = [
          { key: 'dense', name: '矩阵乘 6N_mm', value: f.dense },
          { key: 'ctx', name: 'QKᵀ 和 AV', value: f.attn, hl: 'ctx' },
        ];
        return (
          <div className="pfx">
            <p className="pfx__head">
              参数 <b data-v="params">{fmtYi(p.total)}</b> · {c.heads} 个 head、{c.kvHeads} 组 KV · FFN 隐藏维度 <b data-v="dff">{c.dFf}</b>
            </p>
            <Bars rows={params} total={p.total} unit={fmtYi} />
            <p className="pfx__head">
              训练每个 token <b data-v="flops">{fmtSci(f.total)}</b> FLOPs · attention 的 QKᵀ 和 AV 占 <b data-v="ctx">{pct1(f.attn / f.total)}</b>
            </p>
            <Bars rows={flops} total={f.total} unit={fmtSci} />
            <p className="pfx__note">
              RMSNorm、不共享、没有偏置（和 Llama 一样），每个 head 128 维；norm 的参数不到总数的千分之一，不画。N_mm 是各层的投影和 FFN 加上输出矩阵，输入嵌入是查表，不算矩阵乘。QKᵀ 和 AV 按完整的 T×T 算，不按 causal 减半。
            </p>
          </div>
        );
      }}
    </Explorable>
  );
}
