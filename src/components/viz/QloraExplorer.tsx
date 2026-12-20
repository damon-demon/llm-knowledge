import { INT4, NF4, QL_B_INIT, QL_BLOCKS, QL_GPUS, QL_M_INIT, QL_MODELS, QL_N, QL_R_INIT, QL_RANKS, QLX, qlHistogram, qlMemory, qlReadouts, qlSamples, qlxRowY, qlxV, qlxX } from '../../lib/qlora-nf4';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  /** QL_MODELS 的下标 */
  m: number;
  r: number;
  block: number;
  dq: boolean;
}

const XS = qlSamples();
const ROWS = ['全量微调', 'LoRA', 'QLoRA'] as const;

/**
 * 上面三根横条是同一个模型三种做法的模型状态，分成 4 bit 的权重、量化常数、BF16 的参数和训练的部分（参数、梯度、Adam 状态）；
 * 全量微调总是超出横轴，画到头加一个箭头；竖的虚线是 24、48、80 GB 的显卡。下面是分块除以 absmax 以后的 4096 个数的直方图，和 NF4、INT4 的格点。
 * 联动 key：mem（三根横条和第一行读数 ↔ qlora_nf4.py 里 memory 的 QLoRA 一行）、bits（第二行读数 ↔ const_bits 的双重量化一行）、
 * nf4、int4（两排格点和各自的误差读数 ↔ nf4_levels、int4_levels 的 return）。
 */
export function QloraPlot({ m, r, block, dq }: Props) {
  const model = QL_MODELS[m];
  const mem = qlMemory(model.c, r, block, dq);
  const rd = qlReadouts(model.c, r, block, dq);
  const ax = model.axis;
  const x = (bytes: number) => qlxX(bytes, ax);
  const segs: [string, number][][] = [
    [['train', mem.full]],
    [
      ['bf16', mem.lora - mem.train],
      ['train', mem.train],
    ],
    [
      ['w4', mem.w4],
      ['const', mem.consts],
      ['bf16', mem.rest],
      ['train', mem.train],
    ],
  ];
  const totals = [mem.full, mem.lora, mem.qlora];
  const labels = [rd.full, rd.lora, rd.qlora];
  const gpus = QL_GPUS.filter((g) => g <= ax);
  const ticks = Array.from({ length: ax / model.step + 1 }, (_, i) => i * model.step);
  const hist = qlHistogram(XS, block, QLX.BINS);
  const hmax = Math.max(...hist);
  const bw = (QLX.HX1 - QLX.X0) / QLX.BINS;
  const legend: [string, string, number, number][] = [
    ['bf16', 'BF16 的参数', 8, 8],
    ['w4', '4 bit 的权重', 140, 8],
    ['const', '量化常数', 8, 22],
    ['train', '训练的参数、梯度和 Adam 状态', 140, 22],
  ];
  return (
    <div className="qlx" data-model={model.name} data-r={r} data-block={block} data-dq={dq ? 'on' : 'off'}>
      <Board
        width={QLX.W}
        height={QLX.H}
        label={`${model.name}，7 个线性层都加秩 ${r} 的 LoRA，每 ${block} 个权重一块，双重量化${dq ? '开' : '关'}：模型状态（不含激活）全量微调 ${rd.full}、LoRA ${rd.lora}、QLoRA ${rd.qlora}；4 bit 的权重平均每个 ${rd.bits} bit；均方误差 NF4 ${rd.nf4}、INT4 ${rd.int4}`}
      >
        {legend.map(([k, name, lx, ly]) => (
          <g key={k}>
            <rect className={`qlx__seg qlx__seg--${k} qlx__dead`} x={lx} y={ly - 4.5} width={9} height={9} />
            <text className="qlx__name" x={lx + 13} y={ly + 3.5}>
              {name}
            </text>
          </g>
        ))}
        {gpus.length > 0 && (
          <text className="qlx__tick" x={4} y={QLX.ROW0 - 13}>
            显卡（GB）
          </text>
        )}
        {gpus.map((g) => (
          <g key={g} className="qlx__gpu">
            <line x1={x(g * 1e9)} y1={QLX.ROW0 - 10} x2={x(g * 1e9)} y2={QLX.AXIS} />
            <text x={x(g * 1e9)} y={QLX.ROW0 - 13} textAnchor="middle">
              {g}
            </text>
          </g>
        ))}
        {ROWS.map((name, i) => {
          const y = qlxRowY(i);
          let at = 0;
          return (
            <g key={name} className="qlx__bar" data-hl="mem" data-row={name}>
              <text className="qlx__label" x={4} y={y + 3.5}>
                {name}
              </text>
              {segs[i].map(([k, bytes]) => {
                const x0 = x(at);
                at += bytes;
                const w = Number((x(at) - x0).toFixed(2));
                return <rect key={k} className={`qlx__seg qlx__seg--${k}`} x={x0} y={y - QLX.BAR / 2} width={w} height={QLX.BAR} />;
              })}
              {totals[i] / 1e9 > ax && <polygon className="qlx__seg qlx__seg--train" points={`${QLX.X1},${y - 6} ${QLX.X1 + 6},${y} ${QLX.X1},${y + 6}`} />}
              <text className="qlx__val" x={(totals[i] / 1e9 > ax ? QLX.X1 + 6 : x(totals[i])) + 4} y={y + 3.5}>
                {labels[i]}
              </text>
            </g>
          );
        })}
        <line className="qlx__axis" x1={QLX.X0} y1={QLX.AXIS} x2={QLX.X1} y2={QLX.AXIS} />
        {ticks.map((t) => (
          <text key={t} className="qlx__tick" x={x(t * 1e9)} y={QLX.AXIS + 10} textAnchor="middle">
            {t}
          </text>
        ))}
        <text className="qlx__tick" x={QLX.X1 + 14} y={QLX.AXIS + 10}>
          GB
        </text>
        <text className="qlx__name" x={4} y={QLX.HTOP - 8}>
          {`每块除以 absmax 以后的 ${QL_N} 个数，和两种 4 bit 的格点`}
        </text>
        {hist.map((h, i) => {
          const hh = Number(((h / hmax) * (QLX.HBASE - QLX.HTOP)).toFixed(2));
          return <rect key={i} className="qlx__hist" x={Number((QLX.X0 + i * bw).toFixed(2))} y={Number((QLX.HBASE - hh).toFixed(2))} width={Number((bw - 1).toFixed(2))} height={hh} />;
        })}
        <line className="qlx__axis" x1={QLX.X0} y1={QLX.HBASE} x2={QLX.HX1} y2={QLX.HBASE} />
        {(
          [
            ['nf4', 'NF4', NF4, QLX.NF4Y],
            ['int4', 'INT4', INT4, QLX.INT4Y],
          ] as const
        ).map(([k, name, levels, y]) => (
          <g key={k} className={`qlx__levels qlx__levels--${k}`} data-hl={k} data-n={levels.length}>
            <rect className="qlx__hit" x={QLX.X0 - 4} y={y - QLX.TICK / 2 - 2} width={QLX.HX1 - QLX.X0 + 8} height={QLX.TICK + 4} />
            <text className="qlx__label" x={4} y={y + 3.5}>
              {name}
            </text>
            {levels.map((v, j) => (
              <line key={j} className="qlx__lv" x1={qlxV(v)} y1={y - QLX.TICK / 2} x2={qlxV(v)} y2={y + QLX.TICK / 2} />
            ))}
          </g>
        ))}
        {[-1, 0, 1].map((v) => (
          <text key={v} className="qlx__tick" x={qlxV(v)} y={QLX.INT4Y + 18} textAnchor="middle">
            {v === -1 ? '−1' : String(v)}
          </text>
        ))}
      </Board>
      <div className="qlx__read">
        <p className="qlx__row" data-hl="mem">
          {'显存（不含激活）：全量微调 '}
          <b data-v="full">{rd.full}</b>
          {'，LoRA '}
          <b data-v="lora">{rd.lora}</b>
          {'，QLoRA '}
          <b data-v="qlora">{rd.qlora}</b>
        </p>
        <p className="qlx__row" data-hl="bits">
          {'4 bit 的权重平均每个 '}
          <b data-v="bits">{rd.bits}</b>
          {'\u00a0bit，其中量化常数 '}
          <b data-v="consts">{rd.consts}</b>
          {'\u00a0bit'}
        </p>
        <p className="qlx__row" data-hl="nf4">
          {'NF4 的均方误差：'}
          <b data-v="nf4">{rd.nf4}</b>
        </p>
        <p className="qlx__row" data-hl="int4">
          {'INT4 的均方误差：'}
          <b data-v="int4">{rd.int4}</b>
        </p>
      </div>
    </div>
  );
}

export default function QloraExplorer() {
  return (
    <Explorable
      label="全量微调、LoRA 和 QLoRA 的显存，以及 NF4 和 INT4 的分块量化：换模型，拖动秩 r 和块大小，打开或关掉双重量化"
      params={[
        { key: 'm', label: '模型', min: 0, max: QL_MODELS.length - 1, initial: QL_M_INIT, format: (v) => QL_MODELS[v].name },
        { key: 'r', label: '秩 r', min: 0, max: QL_RANKS.length - 1, initial: QL_R_INIT, format: (v) => String(QL_RANKS[v]) },
        { key: 'b', label: '块大小', min: 0, max: QL_BLOCKS.length - 1, initial: QL_B_INIT, format: (v) => String(QL_BLOCKS[v]) },
        { key: 'dq', label: '双重量化', min: 0, max: 1, initial: 1, format: (v) => (v ? '开' : '关') },
      ]}
    >
      {(v) => (
        <>
          <QloraPlot m={v.m} r={QL_RANKS[v.r]} block={QL_BLOCKS[v.b]} dq={v.dq === 1} />
          <p className="qlx__note">
            示意，不含激活：Llama 3.2 1B、Llama 3 8B、Llama 3 70B 的形状来自各自的配置，7 个线性层都加秩 r 的 LoRA。显存只算模型状态，1 GB = 10⁹ 字节：全量微调每个参数 16 字节；LoRA 冻结的原模型每个参数 2 字节（BF16）；QLoRA 只把线性层的权重存成 4 bit，嵌入、输出矩阵和 norm 留在 BF16（用 peft v0.22.0 的 prepare_model_for_kbit_training 时会转成 FP32）；LoRA 的参数每个 16 字节（参数、梯度和 Adam 的两个矩）。下面的 4096 个数是 12 个均匀随机数之和减 6（固定种子），近似标准正态；INT4 是对称的 −7 到 7 乘上 absmax/7；均方误差按没有量化的 absmax 算。
          </p>
        </>
      )}
    </Explorable>
  );
}
