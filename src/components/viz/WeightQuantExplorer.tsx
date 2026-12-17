import {
  fmt2,
  fmtPct,
  fmtSci,
  WQ,
  WQ_BITS,
  WQ_C,
  WQ_COL_W,
  WQ_COL_X,
  WQ_ERR_REF,
  WQ_GROUPS,
  WQ_INIT,
  WQ_METHODS,
  WQ_R,
  WQ_WABS_MAX,
  wqBarH,
  wqHeatH,
  wqHeatW,
  wqRun,
  wqX,
} from '../../lib/weight-quantization';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';
import { Heatmap } from './primitives/Heatmap';

interface Props {
  bits: number;
  /** WQ_GROUPS 的下标：整个张量、每个输出通道、每 8 个 */
  group: number;
  /** WQ_METHODS 的下标：RTN、GPTQ、AWQ */
  method: number;
}

const STEP = WQ.CELL + WQ.GAP;
const COLS = Array.from({ length: WQ_C }, (_, j) => j);
const GROUP_TEXT = ['整个张量一个 scale', '每个输出通道一个 scale', '每 8 个权重一个 scale'] as const;

/** 共用一个 scale 的范围：整个张量一个框，每个输出通道每行一个，每 8 个一组每行四个 */
function groupBoxes(groupIdx: number): { x: number; y: number; w: number; h: number }[] {
  const size = WQ_GROUPS[groupIdx].size;
  if (size === WQ_R * WQ_C) return [{ x: wqX(0), y: WQ.E_Y, w: wqHeatW, h: wqHeatH }];
  const per = WQ_C / size;
  return Array.from({ length: WQ_R * per }, (_, k) => {
    const i = Math.floor(k / per);
    const j = (k % per) * size;
    return { x: wqX(j), y: WQ.E_Y + i * STEP, w: size * STEP - WQ.GAP, h: WQ.CELL };
  });
}

/**
 * 上面一排柱是每个输入通道的激活平均大小（输入通道 6 用主色），中间是权重的绝对值（灰色，按最大的归一），
 * 下面是量化误差 |W − Ŵ|（警示色，WQ_ERR_REF 以上颜色最浓），框是共用一个 scale 的范围。
 * 联动 key：awq（激活的柱、AWQ 那一行读数）、round（误差热力图、均方误差那一行）、scale（分组的框、scale 个数那一行）、
 * bits（有效比特数那一行）、out（输出误差那一行）、gptq（GPTQ 那一行读数）。分组的框不接指针（画在误差格子上面，会挡住 round），靠读数那一行点亮。
 */
export function WeightQuantPlot({ bits, group, method }: Props) {
  const r = wqRun(bits, group, method);
  const g = WQ_GROUPS[group].size;
  const absW = r.w.map((row) => row.map((v) => Math.abs(v) / WQ_WABS_MAX));
  const errV = r.err.map((row) => row.map((e) => Math.min(1, e / WQ_ERR_REF)));
  return (
    <div className="wqx" data-method={r.method}>
      <Board
        width={WQ.W}
        height={WQ.H}
        label={`${bits} bit、${GROUP_TEXT[group]}、${r.method}：权重的均方误差 ${fmtSci(r.mse)}，输出的相对误差 ${fmtPct(r.out)}，有效比特数 ${fmt2(r.effBits)}`}
      >
        <text className="wqx__title" x={WQ.X0} y={WQ.BAR_TITLE_Y}>
          每个输入通道的激活平均大小
        </text>
        <g className="wqx__bars" data-hl="awq">
          {COLS.map((j) => (
            <rect key={j} className={j === WQ_COL_X ? 'wqx__bar wqx__bar--big' : 'wqx__bar'} x={wqX(j)} y={WQ.BAR_BASE - wqBarH(j)} width={WQ.CELL} height={wqBarH(j)} />
          ))}
        </g>
        <line className="wqx__base" x1={wqX(0)} y1={WQ.BAR_BASE} x2={wqX(0) + wqHeatW} y2={WQ.BAR_BASE} />
        <text className="wqx__title" x={WQ.X0} y={WQ.W_TITLE_Y}>
          权重的绝对值：8 个输出通道 × 32 个输入通道
        </text>
        <Heatmap values={absW} x={WQ.X0} y={WQ.W_Y} cell={WQ.CELL} gap={WQ.GAP} tone="muted" />
        <text className="wqx__title" x={WQ.X0} y={WQ.E_TITLE_Y}>
          {`量化误差 |W − Ŵ|，${WQ_ERR_REF} 以上颜色最浓`}
        </text>
        <g className="wqx__err" data-hl="round">
          <Heatmap values={errV} x={WQ.X0} y={WQ.E_Y} cell={WQ.CELL} gap={WQ.GAP} tone="warn" />
        </g>
        <g className="wqx__groups" data-hl="scale">
          {groupBoxes(group).map((b, k) => (
            <rect key={k} className="wqx__group" x={b.x - 0.5} y={b.y - 0.5} width={b.w + 1} height={b.h + 1} />
          ))}
        </g>
        {[0, WQ_COL_X, WQ_COL_W, WQ_C - 1].map((j) => (
          <text key={j} className={j === WQ_COL_X || j === WQ_COL_W ? 'wqx__col wqx__col--on' : 'wqx__col'} x={wqX(j) + WQ.CELL / 2} y={WQ.COL_Y} textAnchor="middle">
            {String(j)}
          </text>
        ))}
        <text className="wqx__axis" x={WQ.X0 + wqHeatW / 2} y={WQ.AXIS_Y} textAnchor="middle">
          输入通道
        </text>
      </Board>
      <div className="wqx__read mono">
        <p className="wqx__row" data-hl="bits">
          {`${bits} bit，${GROUP_TEXT[group]}：有效比特数 ${bits} + 16/${g} = `}
          <b data-v="eff">{fmt2(r.effBits)}</b>
        </p>
        <p className="wqx__row" data-hl="scale">
          {'scale 一共 '}
          <b data-v="nscale">{String(r.nScales)}</b>
          {' 个，每个管 '}
          <b data-v="g">{String(g)}</b>
          {' 个权重'}
        </p>
        <p className="wqx__row" data-hl="round">
          {'权重的均方误差 '}
          <b data-v="mse">{fmtSci(r.mse)}</b>
        </p>
        <p className="wqx__row" data-hl="out">
          {'输出的相对误差 '}
          <b data-v="out">{fmtPct(r.out)}</b>
        </p>
        {r.method === 'RTN' && <p className="wqx__row">RTN：每个权重直接四舍五入</p>}
        {r.method === 'GPTQ' && (
          <p className="wqx__row" data-hl="gptq">
            GPTQ：逐列量化，误差按 H⁻¹ 补到后面的列
          </p>
        )}
        {r.method === 'AWQ' && (
          <p className="wqx__row" data-hl="awq">
            {'AWQ：搜到 α = '}
            <b data-v="alpha">{fmt2(r.alpha!)}</b>
            {'，输入通道 6 放大 '}
            <b data-v="s">{fmt2(r.sBig!)}</b>
            {' 倍'}
          </p>
        )}
      </div>
    </div>
  );
}

/** weight-quantization 页「图示」：拖动比特数、scale 的分组和方法，看量化误差落在哪、权重误差和输出误差各是多少 */
export default function WeightQuantExplorer() {
  return (
    <Explorable
      label="权重量化：拖动比特数、scale 的分组（整个张量、每个输出通道、每 8 个）和方法（RTN、GPTQ、AWQ），看量化误差的热力图、权重的均方误差、输出的相对误差和有效比特数"
      params={[
        { key: 'bits', label: '比特数', min: WQ_BITS.min, max: WQ_BITS.max, initial: WQ_INIT.bits, format: (v) => `${v} bit` },
        { key: 'group', label: 'scale 的分组', min: 0, max: WQ_GROUPS.length - 1, initial: WQ_INIT.group, format: (v) => WQ_GROUPS[v].name },
        { key: 'method', label: '方法', min: 0, max: WQ_METHODS.length - 1, initial: WQ_INIT.method, format: (v) => WQ_METHODS[v] },
      ]}
    >
      {({ bits, group, method }) => (
        <>
          <WeightQuantPlot bits={bits} group={group} method={method} />
          <p className="wqx__note">
            {`上面一排是 64 个玩具 token 在每个输入通道上的激活平均大小，输入通道 6 大约是别的通道的 10 倍（主色）；中间是权重的绝对值，输入通道 21 那一列放大了 4 倍；下面是量化误差，${WQ_ERR_REF} 以上颜色最浓，框是共用一个 scale 的范围。三种方法都是对称量化、不截断（AWQ 论文另外为权重搜截断的范围，图里没有），scale 取组里绝对值最大的那个除以 2^(b−1) − 1。GPTQ 用这批激活算 H = 2XᵀX、按列补偿误差；AWQ 给每个输入通道乘 mean|x|^α，α 在 0 到 0.95 里按 0.05 搜，取输出误差最小的。输出误差也在这批激活上算，GPTQ 和 AWQ 校准用的就是它，所以图只说明两种方法各改了什么，不代表真实模型上谁更好。示意：权重和激活按公式生成，误差按规则精确算出。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
