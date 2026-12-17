import { batchOf, decodeRowY, decodeStep, fmtB, fmtBytes, fmtIntensity, fmtRate, fmtT, fmtTime, HW, memoryBound, MODEL, PD_B, PD_T, prefillOne, prefillRowY, PX, RIDGE, tokensOf, weightBytes } from '../../lib/prefill-decode';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  /** batch 里的请求数 */
  B: number;
  /** 每个请求的上下文长度（token 数） */
  T: number;
}

interface Bar {
  name: string;
  /** 秒 */
  t: number;
  kind: 'mem' | 'compute';
  /** 这一部分的时间是不是由这根条决定（读写和计算里较大的那个） */
  binding: boolean;
  hl?: string;
}

const r3 = (x: number) => Number(x.toFixed(3));

function Bars({ bars, y }: { bars: Bar[]; y: (i: number) => number }) {
  const max = Math.max(...bars.map((b) => b.t));
  return bars.map((b, i) => {
    const w = b.t / max;
    return (
      <g key={b.name}>
        <text className="pdx__label" x={PX.LABEL_W} y={y(i) + PX.BAR_H - 1} textAnchor="end">
          {b.name}
        </text>
        <rect
          className={`pdx__bar pdx__bar--${b.kind}${b.binding ? '' : ' pdx__bar--slack'}`}
          data-hl={b.hl}
          data-bar={b.name}
          data-w={r3(w)}
          x={PX.X0}
          y={y(i)}
          width={Math.max(0.5, w * PX.BAR_W)}
          height={PX.BAR_H}
          rx={1.5}
        />
      </g>
    );
  });
}

/**
 * decode 一步和 prefill 一个请求的时间：上面四根条是 decode 一步里线性层和 attention 各自的读写和计算，下面两根是一个请求单独 prefill 的读写和计算；
 * 每组按组里最长的一根归一。主色是读写，紫色是计算；每一部分里较短的那根颜色淡，这一部分的时间由较长的那根决定。
 * 联动 key：weight（读权重的条和线性层那一行读数）、kv（读 KV 的条和 attention、显存两行读数）、ttft（prefill 的两根条和 TTFT 那一行读数）。
 */
export function PrefillDecodePlot({ B, T }: Props) {
  const d = decodeStep(B, T);
  const p = prefillOne(T);
  const linMem = memoryBound(d.linear);
  const decodeBars: Bar[] = [
    { name: '读权重', t: d.linear.mem, kind: 'mem', binding: linMem, hl: 'weight' },
    { name: '线性层计算', t: d.linear.compute, kind: 'compute', binding: !linMem },
    { name: '读 KV', t: d.attn.mem, kind: 'mem', binding: memoryBound(d.attn), hl: 'kv' },
    { name: 'attention 计算', t: d.attn.compute, kind: 'compute', binding: !memoryBound(d.attn) },
  ];
  const pMem = p.linear.mem + p.attn.mem;
  const pCompute = p.linear.compute + p.attn.compute;
  const prefillBars: Bar[] = [
    { name: '读写', t: pMem, kind: 'mem', binding: pMem >= pCompute, hl: 'ttft' },
    { name: '计算', t: pCompute, kind: 'compute', binding: pCompute > pMem, hl: 'ttft' },
  ];
  return (
    <div className="pdx" data-b={B} data-t={T}>
      <Board width={PX.W} height={PX.H} label={`batch ${B}、上下文 ${T} 个 token：decode 一步 ${fmtTime(d.step)}，一个请求单独 prefill ${fmtTime(p.ttft)}`} framed={false}>
        <text className="pdx__head" x={4} y={PX.HEAD1}>
          {`decode 一步（batch ${B}，每个请求出 1 个 token）`}
        </text>
        <Bars bars={decodeBars} y={decodeRowY} />
        <text className="pdx__head" x={4} y={PX.HEAD2}>
          {`prefill 一个请求（${T / 1024}K 个 token）`}
        </text>
        <Bars bars={prefillBars} y={prefillRowY} />
      </Board>
      <div className="pdx__read mono">
        <p className="pdx__row" data-hl="weight">
          {'线性层：算术强度 '}
          <b data-v="lin">{fmtIntensity(d.linearIntensity)}</b>
          {` FLOPs/字节（拐点 ${RIDGE}），`}
          <b data-v="linbound">{linMem ? '受带宽限制' : '受算力限制'}</b>
          {'，'}
          <b data-v="lint">{fmtTime(Math.max(d.linear.mem, d.linear.compute))}</b>
        </p>
        <p className="pdx__row" data-hl="kv">
          {'attention：读 KV '}
          <b data-v="kv">{fmtBytes(d.kv)}</b>
          {'，算术强度 '}
          <b data-v="attn">{fmtIntensity(d.attnIntensity)}</b>
          {'，受带宽限制，'}
          <b data-v="attnt">{fmtTime(Math.max(d.attn.mem, d.attn.compute))}</b>
        </p>
        <p className="pdx__row">
          {'TPOT '}
          <b data-v="tpot">{fmtTime(d.step)}</b>
          {'，每秒输出 '}
          <b data-v="rate">{fmtRate(d.throughput)}</b>
          {' 个 token'}
        </p>
        <p className="pdx__row" data-hl="kv">
          {`显存：权重 ${fmtBytes(weightBytes())} + KV = `}
          <b data-v="total">{fmtBytes(d.total)}</b>
          {'，'}
          <b data-v="fit" className={d.fits ? undefined : 'pdx__over'}>
            {d.fits ? '装得下' : '装不下'}
          </b>
          {`（假设显存 ${fmtBytes(HW.memory)}）`}
        </p>
        <p className="pdx__row" data-hl="ttft">
          {'TTFT（单独 prefill，不算排队）'}
          <b data-v="ttft">{fmtTime(p.ttft)}</b>
          {'，线性层每字节权重做 '}
          <b data-v="plin">{fmtIntensity(p.linearIntensity)}</b>
          {' FLOPs'}
        </p>
      </div>
    </div>
  );
}

/** 拖动 batch 和上下文长度，看 decode 一步、prefill 一个请求各被什么限制（prefill-decode 页「图示」） */
export default function PrefillDecodeExplorer() {
  return (
    <Explorable
      label="8B 级的稠密模型：拖动 batch 和上下文长度，看 decode 一步和一个请求单独 prefill 的读写、计算时间"
      params={[
        { key: 'b', label: 'batch', min: PD_B.min, max: PD_B.max, initial: PD_B.initial, format: fmtB },
        { key: 't', label: '上下文长度', min: PD_T.min, max: PD_T.max, initial: PD_T.initial, format: fmtT },
      ]}
    >
      {({ b, t }) => (
        <>
          <PrefillDecodePlot B={batchOf(b)} T={tokensOf(t)} />
          <p className="pdx__note">
            {`示意：8B 级的稠密 GQA 模型（${MODEL.layers} 层、${MODEL.kvHeads} 个 KV head、head 维度 ${MODEL.headDim}、BF16，参数按 80 亿算），假设的 GPU 显存带宽 4 TB/s、BF16 算力 600 TFLOPs/s，不对应哪一款。每一部分取读写和计算中较大的那个，不算调度、采样和 kernel 启动的开销；prefill 的读写只算读一遍权重、写一遍 KV；线性层的算术强度只数读权重，所以读数正好是 batch 和提示长度。时间按这些数精确算出。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
