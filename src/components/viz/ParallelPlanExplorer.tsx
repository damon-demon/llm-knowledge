import {
  PP_CONFIGS,
  PP_HBM,
  PP_INIT,
  PP_MEM_KEYS,
  PP_RECOMP_NAMES,
  PP_RECOMPS,
  PP_TIME_KEYS,
  PP_ZERO_NAMES,
  PPX,
  PPX_TOTAL_X,
  ppMemory,
  ppMicroBatches,
  ppReadouts,
  ppTime,
  ppxChipX,
  ppxMemSegs,
  ppxMemX,
  ppxSlots,
  ppxTimeSegs,
  ppxTimeX,
  type PpMemKey,
  type PpTimeKey,
} from '../../lib/parallel-plan';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const MEM_TICKS: readonly (readonly [number, string])[] = [
  [0, '0'],
  [40e9, '40\u00a0GB'],
  [80e9, '80\u00a0GB'],
  [120e9, '120\u00a0GB'],
  [160e9, '160\u00a0GB'],
];
const TIME_TICKS: readonly (readonly [number, string])[] = [
  [0, '0'],
  [0.25, '25%'],
  [0.5, '50%'],
  [0.75, '75%'],
  [1, '100%'],
];
const NAMES: Record<PpMemKey | PpTimeKey, string> = { param: '参数', grad: '梯度', optim: '优化器状态', act: '激活', compute: '计算（MFU 上限）', recomp: '重算多做的前向', bubble: 'bubble' };
/** 图例：第一行是显存的四对，第二行是时间的三对，每一对的左端 */
const KEY_X: Record<PpMemKey | PpTimeKey, number> = { param: 4, grad: 48, optim: 92, act: 170, compute: 4, recomp: 114, bubble: 212 };

/**
 * 两根横条：上面是每张卡的显存（按 PP_MEM_KEYS 从左往右堆参数、梯度、优化器状态和激活，0 到 160 GB 画 BW 宽，超出的不画，虚线是 80 GB），下面是一步的时间（示意，计算、重算多做的前向和 bubble，加起来是 100%）。
 * 每根条的右边是每段一个小格（格里是那一段颜色的色块），显存条再右边是合计。
 * 联动 key：param、grad、optim、act、compute、recomp、bubble，各是条里的那一段（看不见、是 0 时不画）、它的小格和色块、它们接指针的矩形和一行读数；tp、dp、pp 只有一行读数（和解法里的代码行）；合计那一行没有 key。
 * 看得见的段和色块不接指针。接指针的是透明的矩形：每段一个，正好盖住它自己那一段，再加它的小格（MINW 宽），段再窄、画不下也在小格里指得到。图例没有 key：每一对讲它那一项，点亮别的项时变淡。
 */
export function ParallelPlanPlot({ ci, z, ri }: { ci: number; z: number; ri: number }) {
  const rd = ppReadouts(ci, z, ri);
  const c = PP_CONFIGS[ci];
  const r = PP_RECOMPS[ri];
  const mem = ppMemory(c, z, r);
  const time = ppTime(c, r);
  const memSegs = ppxMemSegs(mem);
  const memSlots = ppxSlots(PP_MEM_KEYS);
  const timeSegs = ppxTimeSegs(time);
  const timeSlots = ppxSlots(timeSegs.map((g) => g.key));
  const bars = [
    ...PP_MEM_KEYS.map((k) => [k, memSegs.filter((g) => g.key === k), memSlots.filter((g) => g.key === k), PPX.Y_MEM] as const),
    ...PP_TIME_KEYS.map((k) => [k, timeSegs.filter((g) => g.key === k), timeSlots.filter((g) => g.key === k), PPX.Y_TIME] as const),
  ];
  return (
    <div className="ppx" data-t={c.t} data-p={c.p} data-ndp={c.n} data-m={ppMicroBatches(c)} data-zero={z} data-recomp={r} data-fit={mem.total <= PP_HBM ? 1 : 0}>
      <Board
        width={PPX.W}
        height={PPX.H}
        label={`并行配置 t × p × N_DP = ${rd.cfg}（m = ${rd.m}）、${rd.zero}、${rd.re}：每张卡显存 ${rd.total}，80\u00a0GB 的卡${rd.fit}；bubble ${rd.bubble}，重算 ${rd.recomp}，MFU 上限 ${rd.compute}（示意）；每张卡每步发张量并行 ${rd.tp}、数据并行 ${rd.dp}，流水线相邻两级之间每个方向 ${rd.pp}`}
      >
        <text className="ppx__title" x={4} y={PPX.TITLE_Y}>
          {'每张卡的显存（虚线是 80\u00a0GB）'}
        </text>
        <text className="ppx__title" x={4} y={PPX.TITLE2_Y}>
          一步的时间（示意：只扣 bubble 和重算）
        </text>
        {bars.map(([k, segs, slots, y]) => (
          <g key={k} className={`ppx__set ppx__set--${k}`} data-hl={k}>
            {segs.map((g) => (
              <rect key="v" className={`ppx__seg ppx__seg--${k}`} x={g.x} y={y} width={g.w} height={PPX.BAR_H} />
            ))}
            {slots.map((g) => (
              <rect key="c" className={`ppx__chip ppx__seg--${k}`} x={ppxChipX(g)} y={y + (PPX.BAR_H - PPX.CHIP_H) / 2} width={PPX.CHIP_W} height={PPX.CHIP_H} />
            ))}
            {segs.map((g) => (
              <rect key="h" className="ppx__hit" x={g.x} y={y} width={g.w} height={PPX.BAR_H} />
            ))}
            {slots.map((g) => (
              <rect key="s" className="ppx__slot" x={g.x} y={y} width={g.w} height={PPX.BAR_H} />
            ))}
          </g>
        ))}
        <line className="ppx__cap" x1={ppxMemX(PP_HBM)} y1={PPX.Y_MEM - 3} x2={ppxMemX(PP_HBM)} y2={PPX.Y_MEM + PPX.BAR_H + 3} />
        <text className="ppx__total" x={PPX_TOTAL_X} y={PPX.Y_MEM + 12}>
          {rd.total}
        </text>
        <line className="ppx__axis" x1={PPX.X0} y1={PPX.AXIS_Y} x2={ppxMemX(PPX.CAP)} y2={PPX.AXIS_Y} />
        {MEM_TICKS.map(([v, name]) => (
          <g key={name}>
            <line className="ppx__axis" x1={ppxMemX(v)} y1={PPX.AXIS_Y} x2={ppxMemX(v)} y2={PPX.AXIS_Y + 3} />
            <text className="ppx__tick" x={ppxMemX(v)} y={PPX.TICK_Y} textAnchor="middle">
              {name}
            </text>
          </g>
        ))}
        <line className="ppx__axis" x1={PPX.X0} y1={PPX.AXIS2_Y} x2={ppxTimeX(1)} y2={PPX.AXIS2_Y} />
        {TIME_TICKS.map(([f, name]) => (
          <g key={name}>
            <line className="ppx__axis" x1={ppxTimeX(f)} y1={PPX.AXIS2_Y} x2={ppxTimeX(f)} y2={PPX.AXIS2_Y + 3} />
            <text className="ppx__tick" x={ppxTimeX(f)} y={PPX.TICK2_Y} textAnchor="middle">
              {name}
            </text>
          </g>
        ))}
        <g className="ppx__key">
          {[...PP_MEM_KEYS, ...PP_TIME_KEYS].map((k) => {
            const y = (PP_MEM_KEYS as readonly string[]).includes(k) ? PPX.LEGEND_Y : PPX.LEGEND_Y2;
            return (
              <g key={k} className={`ppx__pair ppx__pair--${k}`}>
                <rect className={`ppx__swatch ppx__seg ppx__seg--${k}`} x={KEY_X[k]} y={y - 8} width={10} height={8} />
                <text className="ppx__name" x={KEY_X[k] + 14} y={y}>
                  {NAMES[k]}
                </text>
              </g>
            );
          })}
        </g>
      </Board>
      <div className="ppx__read">
        <p className="ppx__row-read" data-hl="param">
          {'参数（BF16，每个 2\u00a0字节）：'}
          <b data-v="param">{rd.param}</b>
        </p>
        <p className="ppx__row-read" data-hl="grad">
          {'梯度（BF16，每个 2\u00a0字节）：'}
          <b data-v="grad">{rd.grad}</b>
        </p>
        <p className="ppx__row-read" data-hl="optim">
          {'优化器状态（FP32 的主参数和 Adam 的两个矩，每个参数 12\u00a0字节）：'}
          <b data-v="optim">{rd.optim}</b>
        </p>
        <p className="ppx__row-read" data-hl="act">
          {'激活（1F1B 的第一级存 min(m, p) 个 micro-batch，每个 L/p 层）：'}
          <b data-v="act">{rd.act}</b>
        </p>
        <p className="ppx__row-read">
          {'每张卡合计 '}
          <b data-v="total">{rd.total}</b>
          {'，80\u00a0GB 的卡'}
          <b data-v="fit">{rd.fit}</b>
        </p>
        <p className="ppx__row-read" data-hl="bubble">
          {'bubble（1F1B 的 (p − 1)/(m + p − 1)，m = 256/N_DP = '}
          <b data-v="m">{rd.m}</b>
          {'）：'}
          <b data-v="bubble">{rd.bubble}</b>
        </p>
        <p className="ppx__row-read" data-hl="recomp">
          {'重算多做的前向（占一步）：'}
          <b data-v="recomp">{rd.recomp}</b>
        </p>
        <p className="ppx__row-read" data-hl="compute">
          {'MFU 上限（示意，只扣 bubble 和重算）：'}
          <b data-v="compute">{rd.compute}</b>
        </p>
        <p className="ppx__row-read" data-hl="tp">
          {'张量并行：每张卡每步发 '}
          <b data-v="tp">{rd.tp}</b>
        </p>
        <p className="ppx__row-read" data-hl="dp">
          {'数据并行：每张卡每步发 '}
          <b data-v="dp">{rd.dp}</b>
        </p>
        <p className="ppx__row-read" data-hl="pp">
          {'流水线：相邻两级之间每个方向每步传 '}
          <b data-v="pp">{rd.pp}</b>
        </p>
      </div>
    </div>
  );
}

/** 三个滑块：并行配置、ZeRO 和重算，都按档的序号；导出给单元测试核对 */
export const PP_PARAMS = [
  { key: 'c', label: '配置 t × p × N_DP', min: 0, max: PP_CONFIGS.length - 1, initial: PP_INIT.c, format: (v: number) => `${PP_CONFIGS[v].t} × ${PP_CONFIGS[v].p} × ${PP_CONFIGS[v].n}` },
  { key: 'z', label: 'ZeRO', min: 0, max: PP_ZERO_NAMES.length - 1, initial: PP_INIT.z, format: (v: number) => PP_ZERO_NAMES[v] },
  { key: 'r', label: '重算', min: 0, max: PP_RECOMPS.length - 1, initial: PP_INIT.r, format: (v: number) => PP_RECOMP_NAMES[PP_RECOMPS[v]] },
];

export default function ParallelPlanExplorer() {
  return (
    <Explorable label="64 张卡上的并行配置：拖动 (t, p, N_DP)、ZeRO 和重算，看每张卡的显存、一步的时间和通信怎样变" params={PP_PARAMS}>
      {({ c, z, r }) => (
        <>
          <ParallelPlanPlot ci={c} z={z} ri={r} />
          <p className="ppx__note">
            示意：一个 70B 模型（Ψ 取 7 × 10¹⁰ 个参数，约和 Llama 2 70B 一样多；激活按 GPT 式的层算，隐藏维度 8,192、64 个头、80 层，不是 Llama 2 70B 的 GQA 和 SwiGLU，这样的层只有 12Lh² ≈ 6.44 × 10¹⁰ 个参数，Ψ 往上取到名字里的 70B），序列长度 4,096，micro-batch b = 1，64 张 80 GB 的卡，全局 batch 256 条序列，所以每个流水线一步 m = 256/N_DP 个 micro-batch。显存按 1 GB = 10⁹ 字节：参数、梯度 BF16 各 2 字节，优化器状态每个参数 12 字节（混合精度 Adam），每张卡存 1/(tp) 的参数，ZeRO 再在 N_DP 张卡之间切（ZeRO-1 切优化器状态，ZeRO-2 再切梯度，ZeRO-3 再切参数）；激活按 2205.05198 v1 §4 的账，t 大于 1 时都开序列并行，选择性重算不存分数和 softmax 那一段，整层重算每层只存输入 2sbh；1F1B 的第一级存 min(m, p) 个 micro-batch、每个 L/p 层，这五种配置都是 80 层的量。嵌入和输出层的激活、通信缓冲、FSDP 临时拼出的整层参数、反向时重算出来的那一层的激活和显存碎片都不画；显存超出 160 GB 的部分不画，合计写在右边。时间只扣两样：bubble 和重算多做的 FLOPs（选择性重算按 2205.05198 v1 附录 A 的正文，每层每个 micro-batch 多 4bs²h 次运算，是 40/39，附录 A 的式 8 比式 7 是 14/13，和正文对不上；整层重算是 4/3），没算通信和掉队，所以计算那一段只是 MFU 的上限。通信按 BF16，含 ring 的 (t − 1)/t 和 (N_DP − 1)/N_DP：张量并行每层每个 micro-batch 4 次 all-reduce 的量（整层重算 6 次，序列并行反向多出的 all-gather 不算）；数据并行累积 m 个 micro-batch，每张卡发 DDP 和 ZeRO-1 的 2Ψ/(tp)、ZeRO-2 的 (m + 1)Ψ/(tp)、ZeRO-3 的 3mΨ/(tp) 个元素再乘 (N_DP − 1)/N_DP；流水线是相邻两级之间一个方向的量。图里的数都按这些设定精确算出。每根条右边的小色块按条里从左往右的顺序各对应一段，窄的段、画不下的段也可以指着它的色块。
          </p>
        </>
      )}
    </Explorable>
  );
}
