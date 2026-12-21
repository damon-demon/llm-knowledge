import {
  NP_FLOOR,
  NP_GAP,
  NP_INTERVAL,
  NP_KEYS,
  NP_KS,
  NP_LAYERS,
  NP_M,
  NP_M_INIT,
  NP_TEMP_INIT,
  NP_TEMPS,
  NPX,
  npCurve,
  npIsNope,
  npReadouts,
  npUniform,
  npxBar,
  npxK,
  npxLayer,
  npxY,
} from '../../lib/nope';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const M_TICKS = [0, 31, 63];
const K_TICKS = [10, 13, 16, 20, 24];
const V_TICKS = [0, 0.5, 1];
const SUP: Record<string, string> = { 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
const pow2 = (k: number) => `2${String(k).replace(/\d/g, (c) => SUP[c])}`;
const LEFT_W = NP_M * NPX.BW;
const points = (c: number[]) => c.map((w, i) => `${npxK(NP_KS[i])},${npxY(w)}`).join(' ');
const PLAIN = points(npCurve(0));

/**
 * 顶上：Llama 4 Scout 的 48 层（照 `transformers` v5.27.1 的配置），每 4 层的第 4 层不加位置编码（主色），其余用 RoPE（灰色）；
 * 左边：内容分数都一样、只有 <bos> 的 value 是 1 时，位置 0 到 63 这一层的输出 1/(m + 1)，框出位置 m；
 * 右边：一个目标 key 的 logit 比其余的高 9 时，它分到的权重随上下文长度 T = 2^10 到 2^24 的曲线，虚线不调温度，实线是开关的档。
 * 联动 key：layers（顶上一行和第三行读数 ↔ nope_interleaved.py 里 nope_layers 的 return）、
 * uniform（柱子和第一行读数 ↔ uniform_output 的 return）、plain / llama4（按开关的档：曲线和第二行读数 ↔ target_weight / llama4_scale 的 return）。
 */
export function NopePlot({ temp, m }: { temp: number; m: number }) {
  const rd = npReadouts(temp, m);
  const key = NP_KEYS[temp];
  const cur = points(npCurve(temp));
  return (
    <div className="nox" data-temp={temp} data-m={m}>
      <Board
        width={NPX.W}
        height={NPX.H}
        label={`位置 ${m} 的输出 ${rd.frac}；${rd.name}：T = 8192 时目标的权重 ${rd.w13}，T = ${pow2(20)} 时 ${rd.w20}`}
      >
        <g className="nox__layers" data-hl="layers">
          <rect className="nox__hit" x={NPX.SX0} y={NPX.SY} width={NP_LAYERS * NPX.SW} height={NPX.SH} />
          {Array.from({ length: NP_LAYERS }, (_, l) => (
            <rect key={l} className={npIsNope(l) ? 'nox__layer nox__layer--nope' : 'nox__layer'} data-l={l} x={npxLayer(l)} y={NPX.SY} width={NPX.SW - 1} height={NPX.SH} />
          ))}
        </g>
        <text className="nox__rowname" x={4} y={NPX.SY + 8}>
          48 层
        </text>
        {[0, 3, 47].map((l) => (
          <text key={l} className="nox__tick" x={Number((npxLayer(l) + (NPX.SW - 1) / 2).toFixed(2))} y={NPX.SY + NPX.SH + 10} textAnchor="middle">
            {String(l)}
          </text>
        ))}
        {V_TICKS.map((v) => (
          <g key={v}>
            <line className="nox__grid" x1={NPX.X0} y1={npxY(v)} x2={NPX.X0 + LEFT_W} y2={npxY(v)} />
            <line className="nox__grid" x1={npxK(10)} y1={npxY(v)} x2={npxK(24)} y2={npxY(v)} />
            <text className="nox__ytick" x={NPX.X0 - 4} y={npxY(v) + 3} textAnchor="end">
              {String(v)}
            </text>
            <text className="nox__ytick" x={npxK(10) - 4} y={npxY(v) + 3} textAnchor="end">
              {String(v)}
            </text>
          </g>
        ))}
        <text className="nox__rowname" x={NPX.X0} y={NPX.Y0 - 6}>
          这一层的输出
        </text>
        <text className="nox__rowname" x={npxK(10)} y={NPX.Y0 - 6}>
          目标分到的权重
        </text>
        <g className="nox__bars" data-hl="uniform">
          <rect className="nox__hit" x={NPX.X0} y={NPX.Y0} width={LEFT_W} height={NPX.YH} />
          {Array.from({ length: NP_M }, (_, i) => (
            <rect key={i} className="nox__bar" data-k={i} x={npxBar(i)} y={npxY(npUniform(i))} width={NPX.BAR} height={Number((NPX.Y0 + NPX.YH - npxY(npUniform(i))).toFixed(2))} />
          ))}
          <rect className="nox__cur" x={Number((npxBar(m) - 0.7).toFixed(2))} y={Number((npxY(npUniform(m)) - 0.7).toFixed(2))} width={NPX.BAR + 1.4} height={Number((NPX.Y0 + NPX.YH - npxY(npUniform(m)) + 1.4).toFixed(2))} />
        </g>
        <line className="nox__floor" x1={npxK(13)} y1={NPX.Y0} x2={npxK(13)} y2={NPX.Y0 + NPX.YH} />
        <text className="nox__flabel" x={npxK(13) + 2} y={NPX.Y0 + 9}>
          {String(NP_FLOOR)}
        </text>
        <g className="nox__curves" data-hl={key}>
          <polyline className="nox__hitline" points={cur} />
          <polyline className="nox__line nox__line--ref" points={PLAIN} />
          <polyline className="nox__line" points={cur} />
        </g>
        {M_TICKS.map((i) => (
          <text key={`m${i}`} className="nox__tick" x={Number((npxBar(i) + NPX.BAR / 2).toFixed(2))} y={NPX.TICK_Y} textAnchor="middle">
            {String(i)}
          </text>
        ))}
        {K_TICKS.map((k) => (
          <text key={`k${k}`} className="nox__tick" x={npxK(k)} y={NPX.TICK_Y} textAnchor="middle">
            {pow2(k)}
          </text>
        ))}
        <text className="nox__rowname" x={NPX.X0 + LEFT_W / 2} y={NPX.NAME_Y} textAnchor="middle">
          位置 m
        </text>
        <text className="nox__rowname" x={(npxK(10) + npxK(24)) / 2} y={NPX.NAME_Y} textAnchor="middle">
          上下文长度 T
        </text>
        <g className="nox__key">
          <rect className="nox__swatch nox__layer nox__layer--nope" x={4} y={NPX.LEGEND_Y - 8} width={8} height={8} />
          <text className="nox__name" x={16} y={NPX.LEGEND_Y}>
            不加位置编码
          </text>
          <rect className="nox__swatch nox__layer" x={84} y={NPX.LEGEND_Y - 8} width={8} height={8} />
          <text className="nox__name" x={96} y={NPX.LEGEND_Y}>
            RoPE
          </text>
          <line className="nox__swatch nox__line" x1={226} y1={NPX.LEGEND_Y - 3} x2={238} y2={NPX.LEGEND_Y - 3} />
          <text className="nox__name" x={242} y={NPX.LEGEND_Y}>
            开关的档
          </text>
          <line className="nox__swatch nox__line nox__line--ref" x1={300} y1={NPX.LEGEND_Y - 3} x2={312} y2={NPX.LEGEND_Y - 3} />
          <text className="nox__name" x={316} y={NPX.LEGEND_Y}>
            不调
          </text>
        </g>
      </Board>
      <div className="nox__read">
        <p className="nox__row-read" data-hl="uniform">
          {`位置 ${m}：均匀地分给 ${m + 1}\u00a0个 key，输出 `}
          <b data-v="frac">{rd.frac}</b>
        </p>
        <p className="nox__row-read" data-hl={key}>
          {`${rd.name}：目标的权重在 T\u00a0=\u00a08192 时 `}
          <b data-v="w13">{rd.w13}</b>
          {`，T\u00a0=\u00a0${pow2(20)} 时 `}
          <b data-v="w20">{rd.w20}</b>
          {`，T\u00a0=\u00a0${pow2(24)} 时 `}
          <b data-v="w24">{rd.w24}</b>
          {`；T\u00a0=\u00a0${pow2(20)} 时 q 乘上 `}
          <b data-v="scale">{rd.scale20}</b>
        </p>
        <p className="nox__row-read" data-hl="layers">
          {`${NP_LAYERS}\u00a0层里每 ${NP_INTERVAL}\u00a0层的第 ${NP_INTERVAL}\u00a0层不加位置编码，共 ${NP_LAYERS / NP_INTERVAL}\u00a0层`}
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：位置 m 和「温度」开关（不调、Llama 4）；导出给单元测试核对 */
export const NP_PARAMS = [
  { key: 'm', label: '位置 m', min: 0, max: NP_M - 1, initial: NP_M_INIT, format: (v: number) => String(v) },
  { key: 't', label: '温度', min: 0, max: NP_TEMPS.length - 1, initial: NP_TEMP_INIT, format: (v: number) => NP_TEMPS[v] },
];

export default function NopeExplorer() {
  return (
    <Explorable label="不加位置编码的层、因果 mask 下的均匀注意力和 Llama 4 的温度：拖动位置 m、切换温度，看 48 层里哪些层不加位置编码、位置 m 这一层的输出和目标的权重随上下文长度怎样变" params={NP_PARAMS}>
      {({ m, t }) => (
        <>
          <NopePlot temp={t} m={m} />
          <p className="nox__note">
            {`顶上是 Llama 4 Scout 的 ${NP_LAYERS} 层（transformers v5.27.1 的默认设置）：每 ${NP_INTERVAL} 层的第 ${NP_INTERVAL} 层不加位置编码、看全部的上文，其余的层用 RoPE、只看自己所在的 8192 个 token 一块。左边按 2305.19466 附录 C.1 的构造精确算出：内容分数都一样、只有位置 0 的 <bos> 的 value 是 1，因果 mask 下位置 m 均匀地看 m + 1 个 key，这一层的输出就是 1/(m + 1)，后面的前馈层能从它读出 m。右边是示意：T 个 key 里一个目标的 logit 比其余的高 ${NP_GAP}，其余的都一样；不调温度时 T 越大目标分到的越少，Llama 4 那一档在不加位置编码的层里给最后一个 query 乘上 1 + 0.1·ln(1 + ⌊T/8192⌋)，虚线是不调的那条。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
