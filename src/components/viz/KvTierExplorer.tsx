import {
  crossover,
  fmtDur,
  fmtTokens,
  KT,
  KT_L,
  KT_LINKS,
  KT_M,
  KT_MODELS,
  KT_T,
  KT_X_TICKS,
  KT_Y_TICKS,
  ktPath,
  ktX,
  ktY,
  kvPerToken,
  loadTime,
  recomputeTime,
  type KtLink,
  type KtModel,
} from '../../lib/kv-tiered-cache';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  /** 前缀的 token 数 */
  T: number;
  link: KtLink;
  model: KtModel;
}

const fmtTick = (s: number): string => (s >= 1 ? `${s} 秒` : `${s * 1e3} 毫秒`);

/**
 * 横轴是前缀长度（对数轴，1K 到 128K），纵轴是时间（对数轴）。主色实线是重新 prefill；警示色虚线是从选中的那一层读回，
 * 另外两层的读回画成淡色的细线。竖线和两个圆点标出当前的前缀长度；空心圆是读回和重算一样快的交点（在横轴范围里才画）。
 * 联动 key：recompute（重算的曲线、它上面的点和重算那一行读数）、load（读回的曲线、它上面的点和读回那一行读数）、cross（交点和交点那一行读数）。
 */
export function KvTierPlot({ T, link, model }: Props) {
  const load = loadTime(T, link, model);
  const re = recomputeTime(T, model);
  const cross = crossover(link, model);
  const inRange = cross !== null && cross >= 2 ** KT_T.min && cross <= 2 ** KT_T.max;
  const x = ktX(T);
  const faster = load < re ? '读回更快' : '重算更快';
  return (
    <div className="kvt" data-link={link.key} data-model={model.key}>
      <Board width={KT.W} height={KT.H} label={`${model.label}，前缀 ${fmtTokens(T)} 个 token，从${link.label}读回 ${fmtDur(load)}，重算 ${fmtDur(re)}，${faster}`}>
        {KT_Y_TICKS.map((t) => (
          <g key={`y${t}`}>
            <line className="kvt__grid" x1={KT.X0} y1={ktY(t)} x2={KT.X1} y2={ktY(t)} />
            <text className="kvt__tick" x={KT.X0 - 3} y={ktY(t) + 3} textAnchor="end">
              {fmtTick(t)}
            </text>
          </g>
        ))}
        {KT_X_TICKS.map((t) => (
          <text key={`x${t}`} className="kvt__tick" x={ktX(t)} y={KT.Y0 + 11} textAnchor="middle">
            {fmtTokens(t)}
          </text>
        ))}
        <line className="kvt__axis" x1={KT.X0} y1={KT.Y0} x2={KT.X1} y2={KT.Y0} />
        <line className="kvt__axis" x1={KT.X0} y1={KT.Y0} x2={KT.X0} y2={KT.Y1} />
        <text className="kvt__tick" x={KT.X1} y={KT.Y0 + 22} textAnchor="end">
          前缀长度（token，对数轴）
        </text>
        {KT_LINKS.filter((l) => l.key !== link.key).map((l) => (
          <path key={l.key} className="kvt__other" data-link={l.key} d={ktPath((t) => loadTime(t, l, model))} />
        ))}
        {/* 透明的命中线先画、画在两条可见曲线下面：指着哪条可见的线，就亮哪条的 key */}
        <g data-hl="recompute">
          <path className="kvt__hit" d={ktPath((t) => recomputeTime(t, model))} />
        </g>
        <g data-hl="load">
          <path className="kvt__hit" d={ktPath((t) => loadTime(t, link, model))} />
        </g>
        <line className="kvt__now" x1={x} y1={KT.Y0} x2={x} y2={KT.Y1} />
        <g className="kvt__re" data-hl="recompute">
          <path className="kvt__curve" d={ktPath((t) => recomputeTime(t, model))} />
          <circle className="kvt__dot" cx={x} cy={ktY(re)} r={3} />
        </g>
        <g className="kvt__load" data-hl="load">
          <path className="kvt__curve" d={ktPath((t) => loadTime(t, link, model))} />
          <circle className="kvt__dot" cx={x} cy={ktY(load)} r={3} />
        </g>
        {inRange && (
          <g className="kvt__cross" data-hl="cross">
            <circle cx={ktX(cross)} cy={ktY(loadTime(cross, link, model))} r={4} />
          </g>
        )}
      </Board>
      <div className="kvt__read mono">
        <p className="kvt__row" data-hl="load">
          {`读回：${fmtTokens(T)} × ${kvPerToken(model) / 1024} KiB ÷ ${link.bw / 1e9} GB/s = `}
          <b data-v="load">{fmtDur(load)}</b>
        </p>
        <p className="kvt__row" data-hl="recompute">
          {'重算：'}
          <b data-v="re">{fmtDur(re)}</b>
          {'，'}
          <b data-v="faster">{faster}</b>
        </p>
        <p className="kvt__row" data-hl={cross === null ? undefined : 'cross'}>
          {cross === null ? (
            <>
              {'没有交点：'}
              <b data-v="cross">多长都是读回快</b>
            </>
          ) : (
            <>
              {'交点约 '}
              <b data-v="cross">{fmtTokens(cross)}</b>
              {' token：短的重算快，长的读回快'}
            </>
          )}
        </p>
      </div>
    </div>
  );
}

/** 拖动前缀长度、选 KV 存在哪一层、选模型，看读回和重算哪个快（kv-tiered-cache 页「图示」） */
export default function KvTierExplorer() {
  return (
    <Explorable
      label="一段算过的前缀，KV 存在显存之外：拖动前缀长度、选存在哪一层和哪个模型，看读回显存和重新 prefill 各要多久"
      params={[
        { key: 't', label: '前缀长度', min: KT_T.min, max: KT_T.max, initial: KT_T.initial, format: (v) => fmtTokens(2 ** v) },
        { key: 'l', label: 'KV 存在', min: KT_L.min, max: KT_L.max, initial: KT_L.initial, format: (v) => KT_LINKS[v].label },
        { key: 'm', label: '模型', min: KT_M.min, max: KT_M.max, initial: KT_M.initial, format: (v) => KT_MODELS[v].label },
      ]}
    >
      {({ t, l, m }) => (
        <>
          <KvTierPlot T={2 ** t} link={KT_LINKS[l]} model={KT_MODELS[m]} />
          <p className="kvt__note">
            {'主色实线是重新 prefill，警示色虚线是从选中的那一层读回，灰色细虚线是另外两层，竖的点线是当前的前缀长度，空心圆是两条线的交点。示意：重算按「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页的模型和假设的 GPU（显存带宽 4 TB/s、BF16 算力 600 TFLOPs/s）算，两个模型都按 80 亿参数、32 层、head 维度 128、BF16，只有 KV head 的个数不同；三种读回的带宽都是假设的（主机内存经 PCIe 32 GB/s、经 RDMA（远程直接内存访问）从别的机器 12.5 GB/s、本地固态硬盘 4 GB/s），不算延迟、不和计算重叠。'}
          </p>
        </>
      )}
    </Explorable>
  );
}
