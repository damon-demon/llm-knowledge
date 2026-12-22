import { OM_INIT, OM_MASTER, OM_OPTS, OM_RANKS, OMX, omReadouts, omSegments, omxX, omxY, type OmSeg } from '../../lib/opt-memory';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const TICKS: readonly number[] = [0, 4, 8, 12, 16];
/** 进联动组 moments 的四根条：AdamW、8-bit AdamW、Lion / Muon、Adafactor；GaLore（第 2 根）的状态单独是 galore 组，SGD 没有状态 */
const MOMENT_BARS: readonly number[] = [0, 1, 3, 4];

const seg = (i: number, s: OmSeg) => <rect key={`${i}${s.part}`} className={`omx__seg omx__seg--${s.part}`} data-opt={i} data-b={s.bytes} x={s.x} y={omxY(i)} width={s.w} height={OMX.BAR_H} />;
const LEGEND: readonly (readonly [string, number, string])[] = [
  ['bf16', 4, 'BF16 参数、梯度'],
  ['master', 106, '主参数'],
  ['m', 158, '一阶矩 m'],
  ['v', 226, '二阶矩 v'],
  ['extra', 294, '缩放、投影矩阵'],
];

/**
 * 每种优化器一根横条，按每个参数的字节从左往右堆：BF16 的参数和梯度、FP32 的主参数、一阶矩 m、二阶矩 v、其他（8-bit 的缩放、GaLore 的投影矩阵），条的右边是合计。
 * 联动 key：master（六根条的主参数段和第一行读数）、moments（AdamW、8-bit AdamW、Lion / Muon、Adafactor 的状态段和第二行读数）、galore（GaLore 那根条的状态段和第三行读数）。
 * 图例没有 key：「BF16 参数、梯度」不在任何一组里，点亮哪一组都变淡；「主参数」只在 master 点亮、而且画了主参数时不变淡；m、v 和「缩放、投影矩阵」在 moments、galore 点亮时不变淡。
 */
export function OptMemoryPlot({ master, r }: { master: number; r: number }) {
  const rd = omReadouts(master, r);
  const segs = OM_OPTS.map((_, i) => omSegments(i, master, r));
  const pick = (bars: readonly number[], parts: readonly string[]) => bars.flatMap((i) => segs[i].filter((s) => parts.includes(s.part)).map((s) => seg(i, s)));
  const all = OM_OPTS.map((_, i) => i);
  const state = ['m', 'v', 'extra'];
  return (
    <div className="omx" data-master={master} data-r={r}>
      <Board
        width={OMX.W}
        height={OMX.H}
        label={`每个参数占的字节，主参数${master === 0 ? '按 FP32 存' : '不存'}，GaLore 的 r = ${r}：${OM_OPTS.map((n, i) => `${n} ${rd.totals[i]}`).join('，')}`}
      >
        <text className="omx__title" x={OMX.X0} y={OMX.TITLE_Y}>
          每个参数占的字节
        </text>
        {OM_OPTS.map((n, i) => (
          <g key={n}>
            <text className="omx__label" x={OMX.LABEL_X} y={omxY(i) + 10.5} textAnchor="end">
              {n}
            </text>
            <text className="omx__total" x={Number((omxX(segs[i].reduce((s, x) => s + x.bytes, 0)) + 4).toFixed(2))} y={omxY(i) + 10.5}>
              {rd.totals[i]}
            </text>
          </g>
        ))}
        <g className="omx__bf16">{pick(all, ['param', 'grad'])}</g>
        <g className="omx__master" data-hl="master">
          {pick(all, ['master'])}
        </g>
        <g className="omx__moments" data-hl="moments">
          {pick(MOMENT_BARS, state)}
        </g>
        <g className="omx__galore" data-hl="galore">
          {pick([2], state)}
        </g>
        <line className="omx__axis" x1={OMX.X0} y1={OMX.AXIS_Y} x2={omxX(OMX.BMAX)} y2={OMX.AXIS_Y} />
        {TICKS.map((t) => (
          <g key={t}>
            <line className="omx__axis" x1={omxX(t)} y1={OMX.AXIS_Y} x2={omxX(t)} y2={OMX.AXIS_Y + 3} />
            <text className="omx__tick" x={omxX(t)} y={OMX.TICK_Y} textAnchor="middle">
              {String(t)}
            </text>
          </g>
        ))}
        <text className="omx__tick" x={omxX(OMX.BMAX / 2)} y={OMX.NAME_Y} textAnchor="middle">
          每个参数的字节
        </text>
        <g className="omx__key">
          {LEGEND.map(([k, x, name]) => (
            <g key={k} className={`omx__pair omx__pair--${k}`}>
              <rect className={`omx__swatch omx__seg omx__seg--${k === 'bf16' ? 'param' : k}`} x={x} y={OMX.LEGEND_Y - 8} width={10} height={8} />
              <text className="omx__name" x={x + 14} y={OMX.LEGEND_Y}>
                {name}
              </text>
            </g>
          ))}
        </g>
      </Board>
      <div className="omx__read">
        <p className="omx__row-read" data-hl="master">
          {'主参数 '}
          <b data-v="master">{rd.master}</b>
          {master === 0 ? '：AdamW 合计 ' : '，更新直接写进 BF16 的参数：AdamW 合计 '}
          <b data-v="adamw">{rd.adamw}</b>
        </p>
        <p className="omx__row-read" data-hl="moments">
          {'AdamW 的 m、v 各 '}
          <b data-v="fp32">{rd.fp32}</b>
          {'；8-bit 的各 '}
          <b data-v="int8">{rd.int8}</b>
          {'，每 2048\u00a0个数一个缩放，共 '}
          <b data-v="scale">{rd.scale}</b>
        </p>
        <p className="omx__row-read" data-hl="galore">
          {'GaLore，r = '}
          <b data-v="r">{rd.r}</b>
          {'：m、v 和投影矩阵各 '}
          <b data-v="each">{rd.each}</b>
          {'，状态是 AdamW 的 '}
          <b data-v="ratio">{rd.ratio}</b>
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：主参数、GaLore 的 r；导出给单元测试核对 */
export const OM_PARAMS = [
  { key: 'w', label: '主参数', min: 0, max: 1, initial: OM_INIT.master, format: (v: number) => OM_MASTER[v] },
  { key: 'r', label: 'GaLore 的 r', min: 0, max: OM_RANKS.length - 1, initial: OM_INIT.r, format: (v: number) => String(OM_RANKS[v]) },
];

export default function OptMemoryExplorer() {
  return (
    <Explorable label="每个参数占几个字节：切换要不要 FP32 的主参数、拖动 GaLore 的 r，看六种优化器的显存账" params={OM_PARAMS}>
      {({ w, r }) => (
        <>
          <OptMemoryPlot master={w} r={OM_RANKS[r]} />
          <p className="omx__note">
            示意：按混合精度训练算，BF16 的参数和梯度各 2 字节，主参数和优化器状态按 FP32、每个数 4 字节，AdamW 合计 16 字节。8-bit AdamW 的 m、v 各 1 字节，每 2048 个数一个缩放，缩放按 FP32 算是本页的取法（论文没写缩放存成什么）。GaLore 和 Adafactor 的状态和矩阵的形状有关，这里按一个 4096 × 4096 的矩阵算：GaLore 存投影以后 r × 4096 的 m、v 和 4096 × r 的投影矩阵，都按 FP32；Adafactor 只存每行、每列一个二阶矩的均值，不带动量。Lion 和 Muon 只存一个动量（Muon 只用于隐藏层的二维矩阵，其余的参数用 AdamW，这里不算）；SGD 不带动量。激活值不在图里。图里的数都按这些设定精确算出。
          </p>
        </>
      )}
    </Explorable>
  );
}
