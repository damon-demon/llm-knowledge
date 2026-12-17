import { fmtNum, MI, MI_B, MI_E, MI_G, MI_INIT, MI_K, MI_RIDGE, MI_ROUTING, MI_SEP_MAX, MI_TICKS, miBarW, miGpuH, miRun, miX, miY } from '../../lib/moe-inference';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  /** MI_E 的下标 */
  e: number;
  k: number;
  /** log₂ batch */
  b: number;
  /** log₂ 专家并行的卡数 */
  g: number;
  /** 0 均匀，1 偏斜 */
  skew: number;
}

/**
 * 上面每根柱是一个 expert 分到的 token（期望，对数轴），到拐点以上的用主色；警示色的虚线是拐点（写在标题里，不和柱子挤在一起），卡不多于 16 张时画出卡与卡的分隔。
 * 下面每根柱是一张卡上所有 expert 的 token 加起来，按最忙的卡归一，虚线是平均。
 * 联动 key：tpe（expert 的柱、第一行读数 ↔ tokens_per_expert 的 return）、ridge（拐点、第二行 ↔ intensity 的 return）、
 * gpu（每张卡的柱和平均线、第三行 ↔ gpu_loads 里按卡求和的一行）、a2a（第四行 ↔ a2a_bytes_per_token 的 return）。
 */
export function MoeInferencePlot({ e, k, b, g, skew }: Props) {
  const r = miRun(e, k, b, g, skew);
  const bw = miBarW(r.experts);
  const per = r.experts / r.gpus;
  const gw = per * bw;
  const maxLoad = Math.max(...r.loads);
  const meanY = MI.G_BASE - miGpuH((r.batch * r.k) / r.gpus, maxLoad);
  const ridgeY = miY(MI_RIDGE);
  const bound = r.intensity >= MI_RIDGE ? '受算力限制' : '受显存带宽限制';
  const clamped = 2 ** g > r.experts;
  return (
    <div className="mie" data-routing={MI_ROUTING[skew]}>
      <Board
        width={MI.W}
        height={MI.H}
        label={`E = ${r.experts}、k = ${r.k}、batch ${r.batch}、${r.gpus} 张卡、${MI_ROUTING[skew]}路由：每个 expert 平均 ${fmtNum(r.meanTokens)} 个 token，算术强度约 ${fmtNum(r.intensity)}，最忙的卡是平均的 ${fmtNum(r.imbalance)} 倍，每个 token 每层跨卡 ${fmtNum(r.a2aToken / 1024)} KiB`}
      >
        <text className="mie__title" x={MI.X0} y={MI.TITLE_Y}>
          {`每个 expert 分到的 token（期望，对数轴；虚线是拐点 ${fmtNum(MI_RIDGE)}）`}
        </text>
        {MI_TICKS.map((t) => (
          <g key={t}>
            <line className="mie__grid" x1={MI.X0} y1={miY(t)} x2={MI.X1} y2={miY(t)} />
            <text className="mie__ax" x={MI.X0 - 3} y={miY(t) + 2.5} textAnchor="end">
              {String(t)}
            </text>
          </g>
        ))}
        <line className="mie__base" x1={MI.X0} y1={MI.BASE} x2={MI.X1} y2={MI.BASE} />
        {Array.from({ length: r.gpus <= MI_SEP_MAX ? r.gpus - 1 : 0 }, (_, i) => (
          <line key={i} className="mie__sep" x1={miX((i + 1) * per, r.experts)} y1={MI.TOP} x2={miX((i + 1) * per, r.experts)} y2={MI.BASE} />
        ))}
        <g className="mie__bars" data-hl="tpe">
          {r.tokens.map((n, j) => (
            <rect
              key={j}
              className={n >= MI_RIDGE ? 'mie__bar mie__bar--hot' : 'mie__bar'}
              x={miX(j, r.experts) + (bw > 2 ? 0.5 : 0)}
              y={miY(n)}
              width={bw > 2 ? bw - 1 : bw}
              height={MI.BASE - miY(n)}
            />
          ))}
        </g>
        <g className="mie__ridge" data-hl="ridge">
          <line className="mie__hit" x1={MI.X0} y1={ridgeY} x2={MI.X1} y2={ridgeY} />
          <line className="mie__ridge-l" x1={MI.X0} y1={ridgeY} x2={MI.X1} y2={ridgeY} />
        </g>
        <text className="mie__title" x={MI.X0} y={MI.G_TITLE_Y}>
          每张卡上的 token（按最忙的卡归一，虚线是平均）
        </text>
        <line className="mie__base" x1={MI.X0} y1={MI.G_BASE} x2={MI.X1} y2={MI.G_BASE} />
        <g className="mie__gpus" data-hl="gpu">
          {r.loads.map((load, i) => (
            <rect
              key={i}
              className="mie__gpu"
              x={MI.X0 + i * gw + (gw > 2 ? 0.5 : 0)}
              y={MI.G_BASE - miGpuH(load, maxLoad)}
              width={gw > 2 ? gw - 1 : gw}
              height={miGpuH(load, maxLoad)}
            />
          ))}
          <line className="mie__hit" x1={MI.X0} y1={meanY} x2={MI.X1} y2={meanY} />
          <line className="mie__mean" x1={MI.X0} y1={meanY} x2={MI.X1} y2={meanY} />
        </g>
        <text className="mie__axis" x={(MI.X0 + MI.X1) / 2} y={MI.AXIS_Y} textAnchor="middle">
          {`expert 0 到 ${r.experts - 1}，按编号连续地分给 ${r.gpus} 张卡`}
        </text>
      </Board>
      <div className="mie__read mono">
        <p className="mie__row" data-hl="tpe">
          {'每个 expert 平均 '}
          <b data-v="mean">{fmtNum(r.meanTokens)}</b>
          {' 个 token；被选中的约 '}
          <b data-v="active">{fmtNum(r.active)}</b>
          {' 个，各 '}
          <b data-v="per">{fmtNum(r.intensity)}</b>
          {' 个'}
        </p>
        <p className="mie__row" data-hl="ridge">
          {'算术强度约 '}
          <b data-v="ai">{fmtNum(r.intensity)}</b>
          {'，最忙的 expert '}
          <b data-v="max">{fmtNum(r.maxTokens)}</b>
          {`；拐点 ${fmtNum(MI_RIDGE)}，`}
          <b data-v="bound">{bound}</b>
        </p>
        <p className="mie__row" data-hl="gpu">
          {'每张卡 '}
          <b data-v="epg">{String(per)}</b>
          {' 个 expert；最忙的卡是平均的 '}
          <b data-v="imb">{fmtNum(r.imbalance)}</b>
          {' 倍'}
          {clamped && `（卡比 expert 多，只用到 ${r.experts} 张）`}
        </p>
        <p className="mie__row" data-hl="a2a">
          {'all-to-all：每个 token 每层跨卡 '}
          <b data-v="a2a">{fmtNum(r.a2aToken / 1024)}</b>
          {' KiB，这一步共 '}
          <b data-v="step">{fmtNum(r.a2aStep / 2 ** 20)}</b>
          {' MiB'}
        </p>
      </div>
    </div>
  );
}

/** moe-inference 页「图示」：拖动 expert 数、k、batch、专家并行的卡数和路由，看每个 expert 分到的 token、算术强度、每张卡的负载和 all-to-all 的字节 */
export default function MoeInferenceExplorer() {
  return (
    <Explorable
      label="MoE 推理：拖动 expert 数 E、每个 token 选的 k、batch、专家并行的卡数和路由（均匀或偏斜），看每个 expert 分到的 token、expert 矩阵乘的算术强度、每张卡上的 expert 数和负载、all-to-all 的字节数"
      params={[
        { key: 'e', label: 'expert 数 E', min: 0, max: MI_E.length - 1, initial: MI_INIT.e, format: (v) => String(MI_E[v]) },
        { key: 'k', label: '每个 token 选 k 个', min: MI_K.min, max: MI_K.max, initial: MI_INIT.k },
        { key: 'b', label: 'batch（token 数）', min: MI_B.min, max: MI_B.max, initial: MI_INIT.b, format: (v) => String(2 ** v) },
        { key: 'g', label: '专家并行的卡数', min: MI_G.min, max: MI_G.max, initial: MI_INIT.g, format: (v) => `${2 ** v} 张` },
        { key: 'skew', label: '路由', min: 0, max: 1, initial: MI_INIT.skew, format: (v) => MI_ROUTING[v] },
      ]}
    >
      {({ e, k, b, g, skew }) => (
        <>
          <MoeInferencePlot e={e} k={k} b={b} g={g} skew={skew} />
          <p className="mie__note">
            {`一层 MoE 在 decode 的一步里：batch 里的每个 token 选 k 个 routed expert。路由按期望算，不抽样：均匀时每个 token 以 k/E 的概率选中每个 expert；偏斜时概率正比于 1/(名次 + 1)（玩具的 Zipf 分布，名次用固定的种子洗过牌，热门 expert 散在各处），超过 1 的截到 1、其余按比例放大。expert 按编号连续地分给各卡，每张卡 E/G 个，不复制。算术强度只算读权重（BF16），等于被选中的 expert 平均分到的 token 数，「受算力限制」「受显存带宽限制」也按这个平均看，偏斜时最热的几个 expert 可能已经过了拐点（主色的柱）；拐点 ${fmtNum(MI_RIDGE)} 用的是「Prefill 与 decode：KV cache、算术强度与 TTFT / TPOT」那一页假设的 GPU。all-to-all 的 hidden 维度取 7168（DeepSeek-V3），dispatch 和 combine 都送 BF16，一个 token 选中的 k 个 expert 各送一份，token 平均地分在各卡上。示意：按这些假设精确算出。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
