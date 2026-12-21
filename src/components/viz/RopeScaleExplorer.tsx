import {
  RS_ALPHA,
  RS_BASE,
  RS_BETA,
  RS_D,
  RS_KEYS,
  RS_L,
  RS_METHOD_INIT,
  RS_METHODS,
  RS_S,
  RS_S_INIT,
  RSX,
  rsOutOfRange,
  rsRatio,
  rsReadouts,
  rsTurns,
  rsxBound,
  rsxH,
  rsxMid,
  rsxX,
} from '../../lib/rope-scaling';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const PAIRS = RS_D / 2;
const TICKS = [0, 16, 32, 48, 63];
const BOUNDS = [
  { r: RS_BETA, name: `r = β = ${RS_BETA}` },
  { r: RS_ALPHA, name: `r = α = ${RS_ALPHA}` },
] as const;

/**
 * 64 对维度各一根柱子：第 i 对的角频率改成原来的几倍（往下每一格再乘上 1/2）；两条虚线是 YaRN 的斜坡的两端。
 * 联动 key：pi、ntk、yarn（当前方法的柱子和第一行读数 ↔ rope_interpolation.py 里三种频率的 return）、
 * ramp（两条虚线 ↔ yarn_ramp 的 return）、temp（温度的读数 ↔ yarn_mscale 的 return）。
 */
export function ScalePlot({ method, sIdx }: { method: number; sIdx: number }) {
  const rd = rsReadouts(method, sIdx);
  const s = rd.s;
  const oob = new Set(rsOutOfRange(method, s));
  const key = RS_KEYS[method];
  const yBottom = RSX.Y0 + RSX.OCTS * RSX.OCT;
  return (
    <div className="rpi" data-method={method} data-s={s}>
      <Board
        width={RSX.W}
        height={RSX.H}
        label={`${RS_METHODS[method]}、s = ${s}：最高频的一对乘上 ${rd.hi}，最低频的一对乘上 ${rd.lo}；不动的 ${rd.keep} 对，除以 s 的 ${rd.full} 对，在 L 内转不满一圈、到长度 sL 时转过训练时没见过的角度的 ${rd.oob} 对`}
      >
        {Array.from({ length: RSX.OCTS + 1 }, (_, k) => (
          <g key={k}>
            <line className="rpi__grid" x1={RSX.X0} y1={RSX.Y0 + k * RSX.OCT} x2={RSX.X0 + PAIRS * RSX.SLOT} y2={RSX.Y0 + k * RSX.OCT} />
            <text className={2 ** k === s ? 'rpi__ytick rpi__ytick--s' : 'rpi__ytick'} x={RSX.X0 - 4} y={RSX.Y0 + k * RSX.OCT + 3} textAnchor="end">
              {k === 0 ? '×1' : `×1/${2 ** k}`}
            </text>
          </g>
        ))}
        <g className="rpi__bars" data-hl={key}>
          <rect className="rpi__hit" x={RSX.X0} y={RSX.Y0} width={PAIRS * RSX.SLOT} height={RSX.OCTS * RSX.OCT} />
          {Array.from({ length: PAIRS }, (_, i) => (
            <rect
              key={i}
              className={oob.has(i) ? 'rpi__bar rpi__bar--oob' : 'rpi__bar'}
              data-i={i}
              x={rsxX(i)}
              y={RSX.Y0}
              width={RSX.BAR}
              height={rsxH(rsRatio(method, i, s))}
            />
          ))}
        </g>
        <g className="rpi__ramp" data-hl="ramp">
          {BOUNDS.map((b) => {
            const x = rsxMid(rsxBound(b.r));
            return (
              <g key={b.r}>
                <line className="rpi__hitline" x1={x} y1={RSX.TOP_Y + 3} x2={x} y2={yBottom} />
                <line className="rpi__bound" x1={x} y1={RSX.TOP_Y + 3} x2={x} y2={yBottom} />
                <text className="rpi__blabel" x={x} y={RSX.TOP_Y} textAnchor="middle">
                  {b.name}
                </text>
              </g>
            );
          })}
        </g>
        <text className="rpi__rowname" x={RSX.NAME_X} y={RSX.I_Y} textAnchor="end">
          第 i 对
        </text>
        <text className="rpi__rowname" x={RSX.NAME_X} y={RSX.R_Y} textAnchor="end">
          rᵢ
        </text>
        {TICKS.map((i) => (
          <g key={i}>
            <text className="rpi__tick" x={rsxMid(i)} y={RSX.I_Y} textAnchor="middle">
              {String(i)}
            </text>
            <text className="rpi__tick" x={rsxMid(i)} y={RSX.R_Y} textAnchor="middle">
              {rsTurns(i, RS_D, RS_BASE, RS_L).toPrecision(3)}
            </text>
          </g>
        ))}
        <g className="rpi__key">
          <rect className="rpi__swatch rpi__bar" x={4} y={RSX.LEGEND_Y - 8} width={10} height={8} />
          <text className="rpi__name" x={18} y={RSX.LEGEND_Y}>
            第 i 对的 θ′ᵢ/θᵢ
          </text>
          <rect className="rpi__swatch rpi__bar--oob" x={130} y={RSX.LEGEND_Y - 8} width={10} height={8} />
          <text className="rpi__name" x={144} y={RSX.LEGEND_Y}>
            转不满一圈、到 sL 时超出见过的角度
          </text>
        </g>
      </Board>
      <div className="rpi__read">
        <p className="rpi__row-read" data-hl={key}>
          {`${RS_METHODS[method]}：最高频的第 0 对乘上 `}
          <b data-v="hi">{rd.hi}</b>
          {`，最低频的第 ${PAIRS - 1} 对乘上 `}
          <b data-v="lo">{rd.lo}</b>
        </p>
        <p className="rpi__row-read">
          {'频率不变的 '}
          <b data-v="keep">{`${rd.keep}\u00a0对`}</b>
          {'，整个除以 s 的 '}
          <b data-v="full">{`${rd.full}\u00a0对`}</b>
          {'，介于两者之间的 '}
          <b data-v="mid">{`${rd.mid}\u00a0对`}</b>
        </p>
        <p className="rpi__row-read">
          {`在 L 内转不满一圈的 ${rd.incomplete} 对里，有 `}
          <b data-v="oob">{`${rd.oob}\u00a0对`}</b>
          {'到长度 sL 时转过训练时没见过的角度'}
        </p>
        <p className="rpi__row-read" data-hl="temp">
          {rd.temp ? (
            <>
              {'注意力的温度：q、k 各乘上 √(1/t) = 0.1 ln s + 1 = '}
              <b data-v="temp">{rd.temp.mscale}</b>
              {'，logits 乘上 1/t = '}
              <b data-v="logit">{rd.temp.logit}</b>
            </>
          ) : (
            <>
              {'注意力的温度：'}
              <b data-v="temp">不改</b>
            </>
          )}
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：方法（PI、NTK-aware、YaRN）和倍数 s 的档位；导出给单元测试核对 */
export const RS_PARAMS = [
  { key: 'm', label: '方法', min: 0, max: RS_METHODS.length - 1, initial: RS_METHOD_INIT, format: (v: number) => RS_METHODS[v] },
  { key: 's', label: '倍数 s', min: 0, max: RS_S.length - 1, initial: RS_S_INIT, format: (v: number) => String(RS_S[v]) },
];

export default function RopeScaleExplorer() {
  return (
    <Explorable
      label="三种 RoPE 插值怎样改每一对维度的频率：拖动方法和倍数 s，看 64 对维度各自的 θ′ᵢ/θᵢ、YaRN 的斜坡的两端和读数"
      params={RS_PARAMS}
    >
      {({ m, s }) => (
        <>
          <ScalePlot method={m} sIdx={s} />
          <p className="rpi__note">
            {`设定：每个注意力头 d = ${RS_D} 维、${PAIRS} 对，base b = 10⁴，训练长度 L = ${RS_L}，要扩到 sL。柱子是第 i 对的角频率改成了原来的几倍（θ′ᵢ/θᵢ，往下每一格再乘上 1/2）。PI 把位置 m 换成 m/s，等于每一对的频率都除以 s；NTK-aware 把 base 换成 b 乘上 s 的 d/(d − 2) 次方，最高频的一对不动、最低频的一对正好除以 s；YaRN 按 rᵢ = L/λᵢ 分段（rᵢ 是第 i 对在训练长度里转的圈数，λᵢ = 2π/θᵢ 是它的波长），两条虚线是它的斜坡的两端：rᵢ > β = ${RS_BETA} 的对不动，rᵢ < α = ${RS_ALPHA} 的对除以 s，中间按 rᵢ 线性过渡（α、β 是 YaRN 论文给 Llama 系列的值，论文说要按模型调）。警示色的柱子在 L 内转不满一圈，到长度 sL 时角度 sL·θ′ᵢ 又超过了训练时最大的 L·θᵢ。数都按这个设定精确算出，不是测出来的效果。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
