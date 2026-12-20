import { LLAMA3_8B, countParams } from '../../lib/param-count';
import { BYTES_FROZEN, LR_MODULES, LR_ON_INIT, LR_R_INIT, LR_RANKS, LOX, lrParams, lrReadouts, lrShapes, lrTrainable, loxRowY, loxX } from '../../lib/lora-budget';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  /** 7 个开关，按 LR_MODULES 的顺序 */
  on: readonly boolean[];
  r: number;
}

const SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹';
const pow10 = (e: number) => `10${String(e).split('').map((ch) => SUP[Number(ch)]).join('')}`;

/**
 * 每行一个矩阵：空心点是整个矩阵 d_out·d_in 的参数，实心点是打开时 LoRA 的 r(d_in + d_out)，横轴是对数；最后一行是整个模型和可训练参数的总数。
 * 联动 key：params（实心点和第一行读数 ↔ lora_layer.py 里 lora_params 的 return）、mem（第三行读数 ↔ memory 里 LoRA 的一行）、
 * flops（第四行读数 ↔ flops_ratio 的 return）。
 */
export function LoraPlot({ on, r }: Props) {
  const c = LLAMA3_8B;
  const shapes = lrShapes(c);
  const n = lrTrainable(c, on, r);
  const total = countParams(c).total;
  const rd = lrReadouts(on, r, c);
  const names = LR_MODULES.filter((_, i) => on[i]);
  const last = LR_MODULES.length;
  const sepY = LOX.TOP + last * LOX.ROW + LOX.GAP / 2;
  const axisY = LOX.TOP + (last + 1) * LOX.ROW + LOX.GAP;
  const ticks = Array.from({ length: LOX.HI - LOX.LO + 1 }, (_, i) => LOX.LO + i);
  return (
    <div className="lox" data-r={r} data-on={names.join(',')}>
      <Board width={LOX.W} height={LOX.H} label={`秩 r = ${r}，${names.length ? `LoRA 加在 ${names.join('、')} 上` : '没有给任何矩阵加 LoRA'}：可训练参数 ${rd.params}，占全部参数的 ${rd.share}；显存（不含激活）全量微调 ${rd.full}、LoRA ${rd.lora}；每个 token 的训练 FLOPs 是全量微调的 ${rd.flops}`}>
        <circle className="lox__full lox__dead" cx={8} cy={8} r={3.5} />
        <text className="lox__name" x={16} y={11.5}>
          整个矩阵（最后一行是整个模型）
        </text>
        <circle className="lox__lora lox__dead" cx={196} cy={8} r={3.5} />
        <text className="lox__name" x={204} y={11.5}>
          LoRA 的 A 和 B
        </text>
        {ticks.map((e) => (
          <g key={e}>
            <line className="lox__grid" x1={loxX(10 ** e)} y1={LOX.TOP - 4} x2={loxX(10 ** e)} y2={axisY} />
            <text className="lox__tick" x={loxX(10 ** e)} y={axisY + 12} textAnchor="middle">
              {pow10(e)}
            </text>
          </g>
        ))}
        <line className="lox__sep" x1={2} y1={sepY} x2={LOX.X1} y2={sepY} />
        {shapes.map((m, i) => {
          const y = loxRowY(i);
          const full = m.dIn * m.dOut;
          const k = on[i] ? lrParams(m.dIn, m.dOut, r) : 0;
          return (
            <g key={m.name} className={`lox__mod${on[i] ? '' : ' lox__mod--off'}`} data-mod={m.name}>
              <text className="lox__label" x={4} y={y + 3.5}>
                {m.name}
              </text>
              {k > 0 && <line className="lox__gap" x1={loxX(k)} y1={y} x2={loxX(full)} y2={y} />}
              <circle className="lox__full" cx={loxX(full)} cy={y} r={4} />
              {k > 0 && (
                <g className="lox__pt" data-hl="params" data-n={k}>
                  <circle className="lox__hit" cx={loxX(k)} cy={y} r={9} />
                  <circle className="lox__lora" cx={loxX(k)} cy={y} r={4} />
                </g>
              )}
            </g>
          );
        })}
        <g className="lox__mod lox__mod--total">
          <text className="lox__label lox__label--zh" x={4} y={loxRowY(last) + 3.5}>
            整个模型
          </text>
          {n > 0 && <line className="lox__gap" x1={loxX(n)} y1={loxRowY(last)} x2={loxX(total)} y2={loxRowY(last)} />}
          <circle className="lox__full" cx={loxX(total)} cy={loxRowY(last)} r={4} />
          {n > 0 && (
            <g className="lox__pt" data-hl="params" data-n={n}>
              <circle className="lox__hit" cx={loxX(n)} cy={loxRowY(last)} r={9} />
              <circle className="lox__lora" cx={loxX(n)} cy={loxRowY(last)} r={4} />
            </g>
          )}
        </g>
        <text className="lox__tick" x={4} y={axisY + 26}>
          横轴是参数个数（对数），每格 10 倍
        </text>
      </Board>
      <div className="lox__read">
        <p className="lox__row" data-hl="params">
          {'可训练参数：'}
          <b data-v="params">{rd.params}</b>
          {'，占全部参数的 '}
          <b data-v="share">{rd.share}</b>
        </p>
        <p className="lox__row">
          {'A 和 B 存成 BF16：'}
          <b data-v="file">{rd.file}</b>
          {`（整个模型 ${((BYTES_FROZEN * total) / 1e9).toFixed(1)} GB）`}
        </p>
        <p className="lox__row" data-hl="mem">
          {'显存（不含激活）：全量微调 '}
          <b data-v="full">{rd.full}</b>
          {'，LoRA '}
          <b data-v="lora">{rd.lora}</b>
        </p>
        <p className="lox__row" data-hl="flops">
          {'每个 token 的训练 FLOPs：全量微调的 '}
          <b data-v="flops">{rd.flops}</b>
        </p>
      </div>
    </div>
  );
}

export default function LoraExplorer() {
  return (
    <Explorable
      label="给 Llama 3 8B 加 LoRA：拖动秩 r，逐个打开或关掉 7 个线性层，看可训练参数和占比、A 和 B 的文件大小、显存（不含激活）和训练 FLOPs"
      params={[
        { key: 'r', label: '秩 r', min: 0, max: LR_RANKS.length - 1, initial: LR_R_INIT, format: (v) => String(LR_RANKS[v]) },
        ...LR_MODULES.map((m, i) => ({ key: m, label: m, min: 0, max: 1, initial: LR_ON_INIT[i] ? 1 : 0, format: (v: number) => (v ? '开' : '关') })),
      ]}
    >
      {(v) => (
        <>
          <LoraPlot on={LR_MODULES.map((m) => v[m] === 1)} r={LR_RANKS[v.r]} />
          <p className="lox__note">
            示意，不含激活：形状是 Llama 3 8B 的（d = 4096，32 层，8 组 KV，FFN 隐藏维度 14336），每层 7 个线性层都可以加 LoRA。显存只算模型状态，1 GB = 10⁹ 字节：全量微调按混合精度 Adam 每个参数 16 字节；LoRA 冻结的原模型每个参数 2 字节（BF16），A 和 B 每个参数 16 字节。FLOPs 只算矩阵乘，不算 attention 里 query 和 key 的打分、对 value 的加权求和。
          </p>
        </>
      )}
    </Explorable>
  );
}
