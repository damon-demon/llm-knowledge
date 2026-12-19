import {
  MCX,
  MCX_GEN_INIT,
  MCX_GENS,
  MCX_MODE_INIT,
  MCX_MODE_KEYS,
  MCX_MODE_NAMES,
  MCX_MODES,
  MCX_N_INIT,
  MCX_NS,
  MCX_TRUE_TAIL,
  type McxMode,
  mcxAlive,
  mcxAliveLine,
  mcxAliveY,
  mcxGenX,
  mcxReadouts,
  mcxRun,
  mcxTailLine,
  mcxTailMass,
  mcxTailY,
} from '../../lib/collapse';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  n: number;
  mode: McxMode;
  t: number;
}

const ROW1 = 12;
const GEN_TICKS = [0, 10, 20, 30];
const ALIVE_TICKS = [0, 25, 50];
const TAIL_TICKS: readonly [number, string][] = [
  [0, '0'],
  [0.05, '0.05'],
  [0.1, '0.10'],
  [0.15, '0.15'],
];
/** 图例里三种做法的线从哪里起 */
const KEY_X: Record<McxMode, number> = { replace: 4, keep: 56, accumulate: 178 };

/**
 * 上面一块是三种做法下还活着的类数随代数的变化，下面一块是尾部 20 类的频率之和，横的点线是真实分布的 0.112，替换的线是虚线。
 * 滑块选中的做法画粗，两块里竖的细线和点标出第 t 代。
 * 联动 key：replace、keep、acc（图例和两块里各自的线 ↔ synthetic_data.py 里三种做法各自那一行）、
 * alive（上面一块的点和前两行读数 ↔ alive 的 return）、tail（下面一块的点和第三行读数 ↔ tail_mass 的 return）。
 */
export function CollapsePlot({ n, mode, t }: Props) {
  const rd = mcxReadouts(n, mode, t);
  const counts = mcxRun(n, mode)[t];
  const baseA = MCX.TOPA + MCX.PHA;
  const baseB = MCX.TOPB + MCX.PHB;
  const name = MCX_MODE_NAMES[mode];
  const panels = [
    { id: 'a', top: MCX.TOPA, base: baseA, line: mcxAliveLine },
    { id: 'b', top: MCX.TOPB, base: baseB, line: mcxTailLine },
  ] as const;
  return (
    <div className="mcx" data-n={n} data-mode={mode} data-t={t}>
      <Board width={MCX.W} height={MCX.H} label={`每代 ${n} 个样本、${name}、第 ${t} 代：还活着 ${rd.alive} 类，尾部 20 类里还活着 ${rd.tailAlive} 类，尾部 20 类的频率之和 ${rd.tail}，第 1 类的频率 ${rd.head}`}>
        {MCX_MODES.map((m) => (
          <g key={`k${m}`} className="mcx__key" data-hl={MCX_MODE_KEYS[m]}>
            <line className={`mcx__line mcx__line--${m}`} x1={KEY_X[m]} y1={ROW1 - 3} x2={KEY_X[m] + 14} y2={ROW1 - 3} />
            <text className="mcx__name" x={KEY_X[m] + 18} y={ROW1}>
              {MCX_MODE_NAMES[m]}
            </text>
          </g>
        ))}
        {panels.map((p) => (
          <g key={`ax${p.id}`}>
            <line className="mcx__axis" x1={MCX.X0} y1={p.base} x2={MCX.X1} y2={p.base} />
            <line className="mcx__axis" x1={MCX.X0} y1={p.top} x2={MCX.X0} y2={p.base} />
            {GEN_TICKS.map((g) => (
              <text key={`g${g}`} className="mcx__tick" x={mcxGenX(g)} y={p.base + 11} textAnchor="middle">
                {String(g)}
              </text>
            ))}
          </g>
        ))}
        {ALIVE_TICKS.map((a) => (
          <text key={`a${a}`} className="mcx__tick" x={MCX.X0 - 4} y={mcxAliveY(a) + 3} textAnchor="end">
            {String(a)}
          </text>
        ))}
        {TAIL_TICKS.map(([m, s]) => (
          <text key={`m${s}`} className="mcx__tick" x={MCX.X0 - 4} y={mcxTailY(m) + 3} textAnchor="end">
            {s}
          </text>
        ))}
        <text className="mcx__tick" x={MCX.X1} y={baseA + 24} textAnchor="end">
          纵轴是还活着的类（共 50 类）
        </text>
        <text className="mcx__tick" x={MCX.X1} y={baseB + 24} textAnchor="end">
          横轴是第几代，纵轴是尾部 20 类的频率之和
        </text>
        <line className="mcx__true" x1={MCX.X0} y1={mcxTailY(MCX_TRUE_TAIL)} x2={MCX.X1} y2={mcxTailY(MCX_TRUE_TAIL)} />
        <text className="mcx__tick" x={MCX.X0 + 4} y={mcxTailY(MCX_TRUE_TAIL) - 3}>
          真实分布 0.112
        </text>
        {panels.map((p) => (
          <line key={`gd${p.id}`} className="mcx__guide" x1={mcxGenX(t)} y1={p.top} x2={mcxGenX(t)} y2={p.base} />
        ))}
        {panels.map((p) =>
          MCX_MODES.map((m) => {
            const d = p.line(n, m);
            return (
              <g key={`l${p.id}${m}`} className={`mcx__run${m === mode ? ' mcx__run--on' : ''}`} data-hl={MCX_MODE_KEYS[m]}>
                <path className={`mcx__line mcx__line--${m}`} d={d} />
                <path className="mcx__hit" d={d} />
              </g>
            );
          }),
        )}
        <circle className={`mcx__dot mcx__dot--${mode}`} cx={mcxGenX(t)} cy={mcxAliveY(mcxAlive(counts))} r={3.5} data-hl="alive" />
        <circle className={`mcx__dot mcx__dot--${mode}`} cx={mcxGenX(t)} cy={mcxTailY(mcxTailMass(counts))} r={3.5} data-hl="tail" />
      </Board>
      <div className="mcx__read">
        <p className="mcx__row" data-hl="alive">
          {'还活着的类：'}
          <b data-v="alive">{rd.alive}</b>
          {' / 50'}
        </p>
        <p className="mcx__row" data-hl="alive">
          {'尾部 20 类里还活着：'}
          <b data-v="tailAlive">{rd.tailAlive}</b>
          {' / 20'}
        </p>
        <p className="mcx__row" data-hl="tail">
          {'尾部 20 类的频率之和：'}
          <b data-v="tail">{rd.tail}</b>
          {'（真实分布是 0.112）'}
        </p>
        <p className="mcx__row">
          {'第 1 类的频率：'}
          <b data-v="head">{rd.head}</b>
          {'（真实分布是 0.222）'}
        </p>
      </div>
    </div>
  );
}

export default function CollapseExplorer() {
  return (
    <Explorable
      label="模型崩溃的玩具：拖动每代的样本数、下一代的数据和代数，看三种做法下还活着的类、尾部 20 类的频率之和和第 1 类的频率"
      params={[
        { key: 'n', label: '每代的样本数 n', min: 0, max: MCX_NS.length - 1, initial: MCX_N_INIT, format: (v) => String(MCX_NS[v]) },
        { key: 'm', label: '下一代的数据', min: 0, max: MCX_MODES.length - 1, initial: MCX_MODE_INIT, format: (v) => MCX_MODE_NAMES[MCX_MODES[v]] },
        { key: 't', label: '第几代 t', min: 0, max: MCX_GENS, initial: MCX_GEN_INIT },
      ]}
    >
      {({ n, m, t }) => (
        <>
          <CollapsePlot n={MCX_NS[n]} mode={MCX_MODES[m]} t={t} />
          <p className="mcx__note">
            50 类，第 k 类的真实概率正比于 1/k，尾部是最少见的 20 类。每代的模型就是上一代数据里各类的频率。替换只用新采的 n 个样本；保留 10% 真实数据是新采的 0.9n 个加上第 0 代的前 0.1n 个真实样本；累积是把新采的 n 个加到之前所有的数据上。示意，固定种子（mulberry32，种子 5）。这个种子是挑过的，让第 10 代和第 30 代时还活着的类在四个 n 下都是替换最少、累积最多；换个种子，替换时还活着的类只减不增、累积时不变、保留时保留下来的真实样本里的类不死，这三条照样成立。
          </p>
        </>
      )}
    </Explorable>
  );
}
