import { HS, headShareLayout } from '../../lib/viz-layout';
import { Arrow } from './primitives/Arrow';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';
import { HeadRow } from './primitives/HeadRow';

interface Props {
  name: string;
  heads: number;
  /** KV head 个数（必须整除 heads）；'latent' 表示 MLA 式低秩 latent 缓存 */
  kv: number | 'latent';
  /** 每个 token、每层缓存的数，单位 d_h */
  cache: number;
  /** 同一张对比图里最大的 cache，用来统一底部条的比例尺 */
  max: number;
  /** 数值后面的补充说明，如 '1/8' */
  ratio?: string;
}

const fmt = (n: number) => String(Number(n.toFixed(2)));

/**
 * 一个变体里 query head 怎么共享 K/V：上排 query head，下排缓存的 K/V（或 MLA 的 latent），
 * 底部条是每个 token、每层的 KV cache。联动 key：q、kv、expand（query head 读哪组 K/V 的连线）。
 */
export default function HeadShare({ name, heads, kv, cache, max, ratio }: Props) {
  if (!(max > 0) || !(cache >= 0) || cache > max) throw new Error(`HeadShare "${name}": need 0 <= cache <= max and max > 0`);
  const s = headShareLayout(heads, kv);
  const latent = kv === 'latent';
  const label = latent ? `${name}：${heads} 个 query head，共享一个低秩 latent` : `${name}：${heads} 个 query head，${kv} 组 K/V`;
  return (
    <div className="hs" data-hs={name}>
      <Board width={HS.W} height={HS.H} label={label} framed={false}>
        {s.links.map((l, i) => (
          <Arrow key={`l${i}`} x1={l.from} y1={HS.QY + HS.R} x2={l.to} y2={HS.KY} head={false} dashed={latent} hl={latent ? undefined : 'expand'} />
        ))}
        <HeadRow n={heads} x={HS.PAD} width={HS.W - 2 * HS.PAD} y={HS.QY} r={HS.R} hl="q" />
        {s.latent && <Block x={s.latent.x} y={HS.KY} w={s.latent.w} h={HS.KS} tone="latent" hl="kv" className="hs__latent" />}
        {s.kvs.map((x, i) => (
          <Block key={`k${i}`} x={x - HS.KS / 2} y={HS.KY} w={HS.KS} h={HS.KS} tone="warn" hl="kv" className="hs__kv" />
        ))}
      </Board>
      <div className="hs__bar" aria-hidden="true">
        <span className={latent ? 'hs__fill hs__fill--latent' : 'hs__fill'} style={{ width: `${(cache / max) * 100}%` }} />
      </div>
      <div className="hs__val mono">
        {fmt(cache)}·d<sub>h</sub>
        {ratio && <span className="hs__ratio">（{ratio}）</span>}
      </div>
    </div>
  );
}
