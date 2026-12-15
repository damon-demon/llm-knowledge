import { formatBytes } from '../../lib/format';
import { kvCacheBytes } from '../../lib/kv-cache';
import { Explorable } from './Explorable';

/** 与 Llama 3 8B 相同的配置：32 层、32 个 query head、d_h = 128；BF16，batch 1 */
const BASE = { layers: 32, headDim: 128, batch: 1, bytesPerValue: 2 };
const HEADS = 32;

/** 拖动 KV head 数 G 和序列长度 T，看 MHA / GQA / MQA 的 KV cache（同一比例尺） */
export default function KvCacheExplorer() {
  return (
    <Explorable
      label="KV cache 大小随 KV head 数和序列长度变化"
      params={[
        { key: 'g', label: 'KV head 数 G', min: 0, max: 5, initial: 3, format: (v) => String(2 ** v) },
        { key: 't', label: '序列长度 T', min: 10, max: 17, initial: 12, format: (v) => `${2 ** (v - 10)}K` },
      ]}
    >
      {({ g, t }) => {
        const tokens = 2 ** t;
        const kvHeads = 2 ** g;
        const rows = [
          { key: 'mha', name: `MHA（${HEADS} 组）`, kv: HEADS },
          { key: 'cur', name: `当前：G = ${kvHeads}`, kv: kvHeads },
          { key: 'mqa', name: 'MQA（1 组）', kv: 1 },
        ];
        const max = kvCacheBytes({ ...BASE, kvHeads: HEADS, tokens });
        return (
          <div className="kvx">
            {rows.map((r) => {
              const bytes = kvCacheBytes({ ...BASE, kvHeads: r.kv, tokens });
              return (
                <div className="kvx__row" data-kvx={r.key} key={r.key}>
                  <span className="kvx__name">{r.name}</span>
                  <span className="kvx__bar">
                    <span className="kvx__fill" style={{ width: `${(bytes / max) * 100}%` }} />
                  </span>
                  <span className="kvx__val mono">{formatBytes(bytes)}</span>
                </div>
              );
            })}
            <p className="kvx__note">
              32 层、32 个 query head、d<sub>h</sub> = 128、BF16、batch 1（与 Llama 3 8B 相同的配置）
            </p>
          </div>
        );
      }}
    </Explorable>
  );
}
