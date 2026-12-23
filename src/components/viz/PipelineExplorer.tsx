import { PS_INIT, PS_KINDS, PS_MS, PS_NAMES, PS_PS, PSX, psReadouts, psSimulate, psxBlocks, psxIdle, psxLabels, psxLane, psxScale, psxTicks, psxX, type PsKey } from '../../lib/pipeline-schedule';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

/** 图例：每个 key 一对（色块和名字），色块的左端；ZB-H1 多一对 W，反向那一对的名字也不一样 */
const LEGEND: Record<'plain' | 'zb', readonly (readonly [PsKey, number, string])[]> = {
  plain: [
    ['fwd', 4, '前向 F'],
    ['bwd', 64, '反向（B 和 W 一起）'],
    ['idle', 190, '空闲'],
  ],
  zb: [
    ['fwd', 4, '前向 F'],
    ['bwd', 60, 'B（对输入的梯度）'],
    ['wgrad', 172, 'W（对权重的梯度）'],
    ['idle', 290, '空闲'],
  ],
};
const BWD_ROW = { plain: '反向（B 和 W 一起）', zb: 'B（对输入的梯度）' } as const;
const REL = { gpipe: '(p − 1)/m', '1f1b': '(p − 1)/m', inter: '(p − 1)/(vm)', zbh1: '(p − 1)/(3m)' } as const;
/** 最多同时存的个数怎么数：交错的一个 chunk 算半个，ZB-H1 只等 W 的 micro-batch 也算一个；读数和读屏说明都写 */
const PEAK_NOTE = { gpipe: '', '1f1b': '', inter: '（一个 chunk 的算 1/2 个）', zbh1: '（只等 W 的也算一个）' } as const;

/**
 * p 条泳道，每条是一级（一张卡），横轴是时间，长度按同样 p、m 时 GPipe 的一步（psxScale）画；每个动作一个方块，空着的时间画成灰的方块。
 * 联动 key：fwd（前向）、bwd（反向，ZB-H1 里是 B）、wgrad（ZB-H1 的 W）、idle（空闲），各是那一类的全部方块、m = 8 时方块里的数字、图例里它的色块和一行读数；最后一行读数没有 key。
 * 方块和图例的色块自己接指针，只接它的内部（pointer-events: fill），描边不算，所以接指针的地方就是看得见的那一块；窄的方块也可以指着图例里它的色块（10 × 8）。
 * 图例的名字不接指针，点亮别的 key 时变淡。
 */
export function PipelinePlot({ ki, pi, mi }: { ki: number; pi: number; mi: number }) {
  const rd = psReadouts(ki, pi, mi);
  const kind = PS_KINDS[ki];
  const p = PS_PS[pi];
  const m = PS_MS[mi];
  const runs = psSimulate(kind, p, m);
  const scale = psxScale(p, m);
  const blocks = psxBlocks(runs, scale);
  const idle = psxIdle(runs, scale);
  const labels = psxLabels(blocks, m);
  const legend = LEGEND[kind === 'zbh1' ? 'zb' : 'plain'];
  return (
    <div className="psx" data-kind={kind} data-p={p} data-m={m}>
      <Board
        width={PSX.W}
        height={PSX.H}
        label={`${rd.kind}，p = ${p}、m = ${m}：一步用时 ${rd.span}，每级空闲 ${rd.idle}，占一步的 ${rd.share}，是理想时间 3m 的 ${rd.rel}；每级最多同时存 ${rd.peak}\u00a0个 micro-batch 的激活${PEAK_NOTE[kind]}`}
      >
        <text className="psx__title" x={4} y={PSX.TITLE_Y}>
          {`每一级在一步里做什么（${rd.kind}，横轴是时间）`}
        </text>
        {runs.map((_, r) => {
          const { y, h } = psxLane(p, r);
          return (
            <text key={r} className="psx__lane" x={PSX.LANE_X} y={Number((y + h / 2 + 3).toFixed(2))} textAnchor="end">
              {`第 ${r} 级`}
            </text>
          );
        })}
        {legend.map(([k, lx]) => (
          <g key={k} className={`psx__set psx__set--${k}`} data-hl={k}>
            {(k === 'idle' ? idle : blocks.filter((b) => b.key === k)).map((b) => (
              <rect key={`${b.r} ${b.x}`} className={`psx__act psx__act--${k}${b.chunk === 1 ? ' psx__act--c1' : ''}`} x={b.x} y={b.y} width={b.w} height={b.h} />
            ))}
            {labels && k !== 'idle'
              ? blocks
                  .filter((b) => b.key === k)
                  .map((b) => (
                    <text key={`t${b.r} ${b.x}`} className="psx__mb" x={Number((b.x + b.w / 2).toFixed(2))} y={Number((b.y + b.h / 2 + 3).toFixed(2))} textAnchor="middle">
                      {b.mb}
                    </text>
                  ))
              : null}
            <rect className={`psx__chip psx__act--${k}`} x={lx} y={PSX.LEGEND_Y - PSX.CHIP_H} width={PSX.CHIP_W} height={PSX.CHIP_H} />
          </g>
        ))}
        <line className="psx__axis" x1={PSX.X0} y1={PSX.AXIS_Y} x2={psxX(scale, scale)} y2={PSX.AXIS_Y} />
        {psxTicks(scale).map((t) => (
          <g key={t}>
            <line className="psx__axis" x1={psxX(t, scale)} y1={PSX.AXIS_Y} x2={psxX(t, scale)} y2={PSX.AXIS_Y + 3} />
            <text className="psx__tick" x={psxX(t, scale)} y={PSX.TICK_Y} textAnchor="middle">
              {t}
            </text>
          </g>
        ))}
        <text className="psx__tick" x={psxX(scale / 2, scale)} y={PSX.NAME_Y} textAnchor="middle">
          时间（前向 T_F = 1，示意）
        </text>
        <g className="psx__key">
          {legend.map(([k, lx, name]) => (
            <text key={k} className={`psx__name psx__pair--${k}`} x={lx + PSX.CHIP_W + 4} y={PSX.LEGEND_Y}>
              {name}
            </text>
          ))}
        </g>
      </Board>
      <div className="psx__read">
        <p className="psx__row-read" data-hl="fwd">
          {`前向 F：每级 ${rd.nf}\u00a0次、每次 ${rd.df}，共 `}
          <b data-v="fwd">{rd.fwd}</b>
        </p>
        <p className="psx__row-read" data-hl="bwd">
          {`${BWD_ROW[kind === 'zbh1' ? 'zb' : 'plain']}：每级 ${rd.nb}\u00a0次、每次 ${rd.db}，共 `}
          <b data-v="bwd">{rd.bwd}</b>
        </p>
        {kind === 'zbh1' ? (
          <p className="psx__row-read" data-hl="wgrad">
            {`W（对权重的梯度）：每级 ${rd.nw}\u00a0次、每次 ${rd.dw}，共 `}
            <b data-v="wgrad">{rd.wgrad}</b>
          </p>
        ) : null}
        <p className="psx__row-read" data-hl="idle">
          {'每级空闲（气泡）'}
          <b data-v="idle">{rd.idle}</b>
          {'，占一步的 '}
          <b data-v="share">{rd.share}</b>
          {'，是理想时间 3m 的 '}
          <b data-v="rel">{rd.rel}</b>
          {`，就是 ${REL[kind]}`}
        </p>
        <p className="psx__row-read">
          {'一步用时 '}
          <b data-v="span">{rd.span}</b>
          {'；每级最多同时存 '}
          <b data-v="peak">{rd.peak}</b>
          {`\u00a0个 micro-batch 的激活${PEAK_NOTE[kind]}`}
        </p>
      </div>
    </div>
  );
}

/** 三个滑块：调度、级数、micro-batch 数，都按档的序号；导出给单元测试核对 */
export const PS_PARAMS = [
  { key: 'k', label: '调度', min: 0, max: PS_KINDS.length - 1, initial: PS_INIT.k, format: (v: number) => PS_NAMES[PS_KINDS[v]] },
  { key: 'p', label: '流水线级数 p', min: 0, max: PS_PS.length - 1, initial: PS_INIT.p, format: (v: number) => String(PS_PS[v]) },
  { key: 'm', label: 'micro-batch 数 m', min: 0, max: PS_MS.length - 1, initial: PS_INIT.m, format: (v: number) => String(PS_MS[v]) },
];

export default function PipelineExplorer() {
  return (
    <Explorable label="流水线的四种调度：拖动调度、级数 p 和 micro-batch 数 m，看每一级什么时候空着、最多同时存几个 micro-batch 的激活" params={PS_PARAMS}>
      {({ k, p, m }) => (
        <>
          <PipelinePlot ki={k} pi={p} mi={m} />
          <p className="psx__note">
            示意：每一行是一级（一张卡），横轴是时间。前向 T_F = 1，整个反向 2（2104.04473 v5 图 3 假设反向是前向的两倍）；ZB-H1 把反向拆成 B（对输入的梯度）和 W（对权重的梯度），各 1（2401.10241 v1 §2 假设 T_F = T_B = T_W）；交错 1F1B 每张卡两个 chunk，每个 chunk 的前向 1/2、反向 1，第二个 chunk 画得淡一些。不计级间传激活和梯度的时间。每一级按本页的规则排顺序，一个动作等它依赖的动作做完才开始，图里的数都按这些设定精确算出。横轴按同样 p、m 时 GPipe 的一步画，短的调度右边空着。每级最多同时存的个数里，交错的一个 chunk 算 1/2 个，ZB-H1 只等 W 的 micro-batch 也算一个。m = 8 时 GPipe、1F1B 和 ZB-H1 的方块里写着第几个 micro-batch（从 0 数），交错的方块太窄，不写。窄的方块也可以指着图例里它的色块。DualPipe 不在图里。
          </p>
        </>
      )}
    </Explorable>
  );
}
