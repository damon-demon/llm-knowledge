import {
  RB_BASE_INIT,
  RB_BASE_NAMES,
  RB_BASES,
  RB_D,
  RB_L_INIT,
  RB_LS,
  RBX,
  RBX_BOTTOM,
  rbIncomplete,
  rbReadouts,
  rbxMid,
  rbxX,
  rbxY,
} from '../../lib/rope-base';
import { ropeWavelength } from '../../lib/rope';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const PAIRS = RB_D / 2;
const TICKS = [0, 16, 32, 48, 63];
const DECADES = Array.from({ length: RBX.DECS + 1 }, (_, k) => k);
const LABELS = ['1', '', '10²', '', '10⁴', '', '10⁶', '', '10⁸'];
const RIGHT = RBX.X0 + PAIRS * RBX.SLOT;

/**
 * 64 对维度各一根柱子：第 i 对的波长 λᵢ（对数坐标，往上每一格乘上 10）；虚线是训练长度 L，警示色的柱子在 L 内转不满一圈。
 * 联动 key：ladder（64 根柱子和波长的读数 ↔ rope_base_length.py 里 wavelengths 的 return）、
 * incomplete（虚线 L 和转不满一圈的读数 ↔ incomplete_pairs 的 return）、bf16（间隔的读数 ↔ spacing 的 return）。
 */
export function BasePlot({ bIdx, lIdx }: { bIdx: number; lIdx: number }) {
  const rd = rbReadouts(bIdx, lIdx);
  const base = RB_BASES[bIdx];
  const L = RB_LS[lIdx];
  const inc = new Set(rbIncomplete(RB_D, base, L));
  const yL = rbxY(L);
  return (
    <div className="rbl" data-base={base} data-l={L}>
      <Board
        width={RBX.W}
        height={RBX.H}
        label={`base b = ${rd.base}、L = ${L}：波长从第 0 对的 ${rd.lo} 到第 ${PAIRS - 1} 对的 ${rd.hi}；在 L 内转不满一圈的 ${rd.incomplete} 对；位置 ${rd.m} 附近 BF16 相邻两个数差 ${rd.bf16}，FP32 差 ${rd.fp32}`}
      >
        {DECADES.map((k) => (
          <g key={k}>
            <line className="rbl__grid" x1={RBX.X0} y1={RBX_BOTTOM - k * RBX.DEC} x2={RIGHT} y2={RBX_BOTTOM - k * RBX.DEC} />
            {LABELS[k] && (
              <text className="rbl__ytick" x={RBX.X0 - 4} y={RBX_BOTTOM - k * RBX.DEC + 3.5} textAnchor="end">
                {LABELS[k]}
              </text>
            )}
          </g>
        ))}
        <text className="rbl__rowname" x={4} y={RBX_BOTTOM - 7 * RBX.DEC + 3.5}>
          λᵢ
        </text>
        <g className="rbl__bars" data-hl="ladder">
          <rect className="rbl__hit" x={RBX.X0} y={RBX.TOP_Y} width={PAIRS * RBX.SLOT} height={RBX.DEC * RBX.DECS} />
          {Array.from({ length: PAIRS }, (_, i) => {
            const y = rbxY(ropeWavelength(i, RB_D, base));
            return (
              <rect
                key={i}
                className={inc.has(i) ? 'rbl__bar rbl__bar--inc' : 'rbl__bar'}
                data-i={i}
                x={rbxX(i)}
                y={y}
                width={RBX.BAR}
                height={Number((RBX_BOTTOM - y).toFixed(2))}
              />
            );
          })}
        </g>
        <g className="rbl__limit" data-hl="incomplete">
          <line className="rbl__hitline" x1={RBX.X0} y1={yL} x2={RIGHT} y2={yL} />
          <line className="rbl__len" x1={RBX.X0} y1={yL} x2={RIGHT} y2={yL} />
          <text className="rbl__llabel" x={RBX.X0 + 2} y={Number((yL - 3).toFixed(2))}>
            {`L = ${L}`}
          </text>
        </g>
        <text className="rbl__rowname" x={RBX.NAME_X} y={RBX.I_Y} textAnchor="end">
          第 i 对
        </text>
        {TICKS.map((i) => (
          <text key={i} className="rbl__tick" x={rbxMid(i)} y={RBX.I_Y} textAnchor="middle">
            {String(i)}
          </text>
        ))}
        <g className="rbl__key">
          <rect className="rbl__swatch rbl__bar" x={4} y={RBX.LEGEND_Y - 8} width={10} height={8} />
          <text className="rbl__name" x={18} y={RBX.LEGEND_Y}>
            在 L 内转得满一圈
          </text>
          <rect className="rbl__swatch rbl__bar--inc" x={150} y={RBX.LEGEND_Y - 8} width={10} height={8} />
          <text className="rbl__name" x={164} y={RBX.LEGEND_Y}>
            λᵢ &gt; L，在 L 内转不满一圈
          </text>
        </g>
      </Board>
      <div className="rbl__read">
        <p className="rbl__row-read" data-hl="ladder">
          {'波长 λᵢ = 2π/θᵢ 从第 0 对的 '}
          <b data-v="lo">{rd.lo}</b>
          {` 到第 ${PAIRS - 1} 对的 `}
          <b data-v="hi">{rd.hi}</b>
        </p>
        <p className="rbl__row-read" data-hl="incomplete">
          {'在训练长度 L = '}
          <b data-v="L">{String(L)}</b>
          {' 内转不满一圈的 '}
          <b data-v="inc">{`${rd.incomplete}\u00a0对`}</b>
          {rd.first === null ? null : (
            <>
              {'（'}
              <b data-v="range">{`第 ${rd.first} 到 ${PAIRS - 1} 对`}</b>
              {'）'}
            </>
          )}
        </p>
        <p className="rbl__row-read" data-hl="bf16">
          {'位置 L − 1 = '}
          <b data-v="m">{String(rd.m)}</b>
          {' 附近相邻两个可表示的数，BF16 差 '}
          <b data-v="bf16">{rd.bf16}</b>
          {'，FP32 差 '}
          <b data-v="fp32">{rd.fp32}</b>
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：base b 和训练长度 L 的档位；导出给单元测试核对 */
export const RB_PARAMS = [
  { key: 'b', label: 'base b', min: 0, max: RB_BASES.length - 1, initial: RB_BASE_INIT, format: (v: number) => RB_BASE_NAMES[v] },
  { key: 'l', label: '训练长度 L', min: 0, max: RB_LS.length - 1, initial: RB_L_INIT, format: (v: number) => String(RB_LS[v]) },
];

export default function RopeBaseExplorer() {
  return (
    <Explorable
      label="RoPE 的波长和训练长度：拖动 base b 和训练长度 L，看 64 对维度的波长、在 L 内转不满一圈的对和位置的精度"
      params={RB_PARAMS}
    >
      {({ b, l }) => (
        <>
          <BasePlot bIdx={b} lIdx={l} />
          <p className="rbl__note">
            {`设定：每个注意力头 d = ${RB_D} 维、${PAIRS} 对。柱子是第 i 对的波长 λᵢ = 2π/θᵢ（θᵢ = b 的 −2i/d 次方），纵轴是对数坐标，往上每一格乘上 10；虚线是训练长度 L。警示色的柱子比虚线高，λᵢ > L，这些对在训练长度内转不满一圈，训练时只见过一段弧。最下面一行是位置 L − 1 本身用 BF16（8 位有效二进制位）和 FP32（24 位）存时，它附近相邻两个可表示的数差多少；FP32 能精确表示 2²⁴ = 16,777,216 以内的每个整数。数都按这个设定精确算出，不是测出来的效果。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
