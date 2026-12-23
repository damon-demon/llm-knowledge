import { AM_INIT, AM_SEQS, AM_SHAPE, AM_TERMS, AM_TPS, AMX, amChipX, amLayer, amReadouts, amSegments, amSlots, amTerms, amTotalX, amxX, type AmTerm } from '../../lib/act-memory';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const TICKS: readonly (readonly [number, string])[] = [
  [0, '0'],
  [0.25, '25%'],
  [0.5, '50%'],
  [0.75, '75%'],
  [1, '100%'],
];
const NAMES: Record<AmTerm, string> = { score: '分数和 softmax', attn: 'attention 的线性部分', mlp: 'MLP', ln: 'LayerNorm', mask: 'dropout 的 mask' };
/** 图例：第一行三对、第二行两对，每一对的左端和它在第几行 */
const KEY_AT: Record<AmTerm, readonly [number, number]> = { score: [4, AMX.LEGEND_Y], attn: [104, AMX.LEGEND_Y], mlp: [236, AMX.LEGEND_Y], ln: [4, AMX.LEGEND_Y2], mask: [86, AMX.LEGEND_Y2] };
const onOff = (v: number) => (v ? '开' : '关');

/**
 * 两根横条画一层存下的激活，同一个比例尺：上面是「什么都不开」（t = 1，三个开关都关，整根条是 BW 宽），下面是当前设置；每根条按 AM_TERMS 的顺序从左往右堆五段，条的右边是每段一个小格（格里是那一段颜色的色块），再右边是合计。
 * 联动 key：score、attn、mlp、ln、mask，各是两根条里的那一段（是 0 时不画）、它的小格和色块、它们接指针的矩形和一行读数；合计那一行没有 key。
 * 看得见的段和色块不接指针。接指针的是透明的矩形：每段一个，正好盖住它自己那一段（不借别的段的位置，所以指着哪种颜色就点亮哪一项），再加它的小格（MINW 宽，amSlots），段再窄也在小格里指得到。图例没有 key：每一对讲它那一项，点亮别的项时变淡。
 */
export function ActMemPlot({ si, ti, sp, sel, fa }: { si: number; ti: number; sp: number; sel: number; fa: number }) {
  const rd = amReadouts(si, ti, sp, sel, fa);
  const s = AM_SEQS[si];
  const t = AM_TPS[ti];
  const o = { sp: sp === 1, sel: sel === 1, fa: fa === 1 };
  const none = { sp: false, sel: false, fa: false };
  const scale = amLayer(s, 1, none);
  const base = amSegments(amTerms(s, 1, none), scale);
  const now = amSegments(amTerms(s, t, o), scale);
  const [sb, sn] = [amSlots(base), amSlots(now)];
  const bars = [
    [base, sb, AMX.Y_BASE],
    [now, sn, AMX.Y_NOW],
  ] as const;
  return (
    <div className="amx" data-s={s} data-t={t} data-sp={sp} data-sel={sel} data-fa={fa}>
      <Board
        width={AMX.W}
        height={AMX.H}
        label={`序列长度 ${s}、张量并行 ${t}，序列并行${onOff(sp)}、选择性重算${onOff(sel)}、FlashAttention ${onOff(fa)}：每层 ${rd.layer}，是什么都不开的 ${rd.ratio}；${AM_SHAPE.L}\u00a0层 ${rd.model}`}
      >
        <text className="amx__title" x={4} y={AMX.TITLE_Y}>
          一层存下的激活（GPT-3 175B 的形状，micro-batch 为 1）
        </text>
        <text className="amx__label" x={AMX.LABEL_X} y={AMX.Y_BASE + 12} textAnchor="end">
          什么都不开
        </text>
        <text className="amx__label" x={AMX.LABEL_X} y={AMX.Y_NOW + 12} textAnchor="end">
          当前设置
        </text>
        {AM_TERMS.map((k) => (
          <g key={k} className={`amx__set amx__set--${k}`} data-hl={k}>
            {bars.flatMap(([segs, , y]) => segs.filter((g) => g.key === k).map((g) => <rect key={`v${y}`} className={`amx__seg amx__seg--${k}`} x={g.x} y={y} width={g.w} height={AMX.BAR_H} />))}
            {bars.flatMap(([, slots, y]) => slots.filter((g) => g.key === k).map((g) => <rect key={`c${y}`} className={`amx__chip amx__seg--${k}`} x={amChipX(g)} y={y + (AMX.BAR_H - AMX.CHIP_H) / 2} width={AMX.CHIP_W} height={AMX.CHIP_H} />))}
            {bars.flatMap(([segs, , y]) => segs.filter((g) => g.key === k).map((g) => <rect key={`h${y}`} className="amx__hit" x={g.x} y={y} width={g.w} height={AMX.BAR_H} />))}
            {bars.flatMap(([, slots, y]) => slots.filter((g) => g.key === k).map((g) => <rect key={`s${y}`} className="amx__slot" x={g.x} y={y} width={g.w} height={AMX.BAR_H} />))}
          </g>
        ))}
        <text className="amx__total" x={amTotalX(sb)} y={AMX.Y_BASE + 12}>
          {rd.layer0}
        </text>
        <text className="amx__total" x={amTotalX(sn)} y={AMX.Y_NOW + 12}>
          {rd.layer}
        </text>
        <line className="amx__axis" x1={AMX.X0} y1={AMX.AXIS_Y} x2={amxX(1)} y2={AMX.AXIS_Y} />
        {TICKS.map(([f, name]) => (
          <g key={name}>
            <line className="amx__axis" x1={amxX(f)} y1={AMX.AXIS_Y} x2={amxX(f)} y2={AMX.AXIS_Y + 3} />
            <text className="amx__tick" x={amxX(f)} y={AMX.TICK_Y} textAnchor="middle">
              {name}
            </text>
          </g>
        ))}
        <text className="amx__tick" x={amxX(0.5)} y={AMX.NAME_Y} textAnchor="middle">
          占「什么都不开」那一层的比例
        </text>
        <g className="amx__key">
          {AM_TERMS.map((k) => (
            <g key={k} className={`amx__pair amx__pair--${k}`}>
              <rect className={`amx__swatch amx__seg amx__seg--${k}`} x={KEY_AT[k][0]} y={KEY_AT[k][1] - 8} width={10} height={8} />
              <text className="amx__name" x={KEY_AT[k][0] + 14} y={KEY_AT[k][1]}>
                {NAMES[k]}
              </text>
            </g>
          ))}
        </g>
      </Board>
      <div className="amx__read">
        <p className="amx__row-read" data-hl="score">
          {'分数和 softmax（5as²b）：'}
          <b data-v="score">{rd.score}</b>
          {'，什么都不开时 '}
          <b data-v="score0">{rd.score0}</b>
        </p>
        <p className="amx__row-read" data-hl="attn">
          {'attention 的线性部分（10sbh）：'}
          <b data-v="attn">{rd.attn}</b>
          {'，什么都不开时 '}
          <b data-v="attn0">{rd.attn0}</b>
        </p>
        <p className="amx__row-read" data-hl="mlp">
          {'MLP（18sbh）：'}
          <b data-v="mlp">{rd.mlp}</b>
          {'，什么都不开时 '}
          <b data-v="mlp0">{rd.mlp0}</b>
        </p>
        <p className="amx__row-read" data-hl="ln">
          {'LayerNorm 的输入（4sbh）：'}
          <b data-v="ln">{rd.ln}</b>
          {'，什么都不开时 '}
          <b data-v="ln0">{rd.ln0}</b>
        </p>
        <p className="amx__row-read" data-hl="mask">
          {'两个 dropout 的 mask（2sbh）：'}
          <b data-v="mask">{rd.mask}</b>
          {'，什么都不开时 '}
          <b data-v="mask0">{rd.mask0}</b>
        </p>
        <p className="amx__row-read">
          {'每层 '}
          <b data-v="layer">{rd.layer}</b>
          {'，是什么都不开的 '}
          <b data-v="ratio">{rd.ratio}</b>
          {`；${AM_SHAPE.L}\u00a0层 `}
          <b data-v="model">{rd.model}</b>
          {'，什么都不开时 '}
          <b data-v="model0">{rd.model0}</b>
        </p>
      </div>
    </div>
  );
}

/** 五个滑块：序列长度和张量并行度按档的序号，三个开关是 0、1；导出给单元测试核对 */
export const AM_PARAMS = [
  { key: 's', label: '序列长度 s', min: 0, max: AM_SEQS.length - 1, initial: AM_INIT.s, format: (v: number) => String(AM_SEQS[v]) },
  { key: 't', label: '张量并行 t', min: 0, max: AM_TPS.length - 1, initial: AM_INIT.t, format: (v: number) => String(AM_TPS[v]) },
  { key: 'sp', label: '序列并行', min: 0, max: 1, initial: AM_INIT.sp, format: onOff },
  { key: 'sel', label: '选择性重算', min: 0, max: 1, initial: AM_INIT.sel, format: onOff },
  { key: 'fa', label: 'FlashAttention', min: 0, max: 1, initial: AM_INIT.fa, format: onOff },
];

export default function ActMemExplorer() {
  return (
    <Explorable label="每层存多少激活：拖动序列长度和张量并行度，开关序列并行、选择性重算和 FlashAttention，看每一项怎样变" params={AM_PARAMS}>
      {({ s, t, sp, sel, fa }) => (
        <>
          <ActMemPlot si={s} ti={t} sp={sp} sel={sel} fa={fa} />
          <p className="amx__note">
            示意：按 2205.05198 v1 §4.1 的账算一层 Transformer 存下的激活，GPT-3 175B 的形状（隐藏维度 12288、96 个头、96 层），micro-batch 为 1；激活按 16 位存，dropout 的 mask 每个元素 1 字节，MB、GB、TB 按 10 进制。只算 Transformer 层里的激活，不算嵌入、输出层和流水线在途的 micro-batch。张量并行时，LayerNorm 的输入、两个 dropout 的 mask、QKV 和 MLP 第一个线性层的输入（共 10sbh）每张卡存一份完整的，别的项除以 t；序列并行把这 10sbh 也按序列切成 1/t，t = 1 时开不开一样。选择性重算不存分数和 softmax 这一段（QKᵀ、softmax、softmax 的 dropout、乘 V），反向时重算；FlashAttention 也不存这一段（反向时重算分数，dropout 的 mask 由随机数状态重新生成），这是本页推的，不算它每行存的 softmax 统计量；两个都开时这一项也只去掉一次。整层重算每层只存输入，不在图里。图里的数都按这些设定精确算出。每根条右边的小色块按条里从左往右的顺序各对应一段，窄的段也可以指着它的色块。
          </p>
        </>
      )}
    </Explorable>
  );
}
