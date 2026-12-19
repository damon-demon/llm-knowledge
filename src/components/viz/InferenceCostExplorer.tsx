import {
  IA_DINF,
  IA_DINF_INIT,
  IA_DINF_LABEL,
  IA_LOSS_INIT,
  IA_LOSSES,
  ICX,
  iaPct,
  iaPow10,
  iaSci,
  iaStats,
  icxCurveFn,
  icxPath,
  icxX,
  icxY,
  slSig,
} from '../../lib/scaling-law';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  /** 目标 loss ℓ */
  l: number;
  /** 部署期间推理的 token 总数 */
  dinf: number;
}

const N_TICKS = [8, 9, 10, 11];
const F_TICKS = [19, 20, 21, 22, 23, 24];
/** 第一行图例：三段短线，每段后面是名字 */
const KEY1 = [
  { cls: 'icx__train', hl: 'train', name: '训练', x: 4 },
  { cls: 'icx__infer', hl: 'total', name: '推理', x: 58 },
  { cls: 'icx__total', hl: 'total', name: '合计（训练加推理）', x: 112 },
] as const;

/**
 * 横轴 log₁₀ N，纵轴 log₁₀ FLOPs，loss 固定为 ℓ。主色是训练的算力 6N·D(N)（N 越小要的 token 越多，靠近下限时趋于无穷），
 * 紫色虚线是推理的算力 2N·D_inf，粗线是两者之和；空心圆点是只算训练最省的 N（Chinchilla 的配比），警示色的圆点是算上推理最省的 N，都画在合计那条曲线上。
 * 联动 key：train（训练的曲线和图例 ↔ inference_aware_scaling.py 里 tokens_for_loss 的 return）、total（推理和合计的曲线、它们的图例和总算力的读数 ↔ total_flops 的 return）、
 * chin（空心圆点、它的图例和只算训练那一行读数 ↔ chinchilla_at_loss 里分 ℓ − E 的一行）、opt（警示色的圆点、它的图例和算上推理那一行读数 ↔ optimal_with_inference 里算导数的一行）。
 */
export function InferenceCostPlot({ l, dinf }: Props) {
  const st = iaStats(l, dinf);
  const base = ICX.TOP + ICX.PH;
  const k = (IA_DINF as readonly number[]).indexOf(dinf);
  const lab = k >= 0 ? IA_DINF_LABEL[k] : iaSci(dinf);
  const train = icxPath(icxCurveFn('train', l, dinf));
  const infer = dinf > 0 ? icxPath(icxCurveFn('infer', l, dinf)) : '';
  const total = icxPath(icxCurveFn('total', l, dinf));
  const at = (pt: { N: number; total: number }) => ({ cx: icxX(Math.log10(pt.N)), cy: icxY(Math.log10(pt.total)) });
  return (
    <div className="icx" data-l={l.toFixed(1)} data-dinf={String(dinf)}>
      <Board
        width={ICX.W}
        height={ICX.H}
        label={`ℓ = ${l.toFixed(1)}、D_inf = ${lab}：只算训练最省 N = ${iaSci(st.chin.N)}，算上推理最省 N = ${iaSci(st.opt.N)}，总算力省下 ${iaPct(st.saving)}`}
      >
        {KEY1.map((k) => (
          <g key={k.cls} className={`icx__key ${k.cls}`} data-hl={k.hl}>
            <line className="icx__line" x1={k.x} y1={10} x2={k.x + 14} y2={10} />
            <text className="icx__name" x={k.x + 18} y={13}>
              {k.name}
            </text>
          </g>
        ))}
        <g className="icx__key" data-hl="chin">
          <circle className="icx__chin" cx={9} cy={26} r={3.5} />
          <text className="icx__name" x={18} y={29}>
            只算训练最省（Chinchilla）
          </text>
        </g>
        <g className="icx__key" data-hl="opt">
          <circle className="icx__opt" cx={170} cy={26} r={3.5} />
          <text className="icx__name" x={179} y={29}>
            算上推理最省
          </text>
        </g>
        <line className="icx__axis" x1={ICX.X0} y1={base} x2={ICX.X1} y2={base} />
        <line className="icx__axis" x1={ICX.X0} y1={ICX.TOP} x2={ICX.X0} y2={base} />
        {F_TICKS.map((t) => (
          <text key={t} className="icx__tick" x={ICX.X0 - 4} y={icxY(t) + 3} textAnchor="end">
            {iaPow10(t)}
          </text>
        ))}
        <text className="icx__tick" x={ICX.X0 - 4} y={ICX.TOP + 3} textAnchor="end">
          FLOPs
        </text>
        <g className="icx__curve icx__train" data-hl="train">
          <path className="icx__line" d={train} />
          <path className="icx__hit" d={train} />
        </g>
        {infer ? (
          <g className="icx__curve icx__infer" data-hl="total">
            <path className="icx__line" d={infer} />
            <path className="icx__hit" d={infer} />
          </g>
        ) : null}
        <g className="icx__curve icx__total" data-hl="total">
          <path className="icx__line" d={total} />
          <path className="icx__hit" d={total} />
        </g>
        <circle className="icx__chin" {...at(st.chin)} r={3.5} data-hl="chin" />
        <circle className="icx__opt" {...at(st.opt)} r={3.5} data-hl="opt" />
        {N_TICKS.map((t) => (
          <text key={t} className="icx__tick" x={icxX(t)} y={base + 12} textAnchor="middle">
            {iaPow10(t)}
          </text>
        ))}
        <text className="icx__tick" x={ICX.X1} y={base + 25} textAnchor="end">
          参数量 N
        </text>
      </Board>
      <div className="icx__read">
        <p className="icx__row" data-hl="chin">
          {'只算训练最省（Chinchilla 的配比）：N = '}
          <b data-v="chin-n">{iaSci(st.chin.N)}</b>
          {'，每参数 '}
          <b data-v="chin-tpp">{slSig(st.chin.tpp)}</b>
          {' 个 token'}
        </p>
        <p className="icx__row" data-hl="opt">
          {'算上推理最省：N = '}
          <b data-v="opt-n">{iaSci(st.opt.N)}</b>
          {'，每参数 '}
          <b data-v="opt-tpp">{slSig(st.opt.tpp)}</b>
          {' 个 token'}
        </p>
        <p className="icx__row" data-hl="total">
          {'总算力（训练加推理）：'}
          <b data-v="chin-total">{iaSci(st.chin.total)}</b>
          {' 对 '}
          <b data-v="opt-total">{iaSci(st.opt.total)}</b>
          {' FLOPs，省下 '}
          <b data-v="saving">{iaPct(st.saving)}</b>
        </p>
      </div>
    </div>
  );
}

export default function InferenceCostExplorer() {
  return (
    <Explorable
      label="目标 loss 和推理需求：拖动 ℓ 和 D_inf，看训练、推理和合计的算力随参数量怎样变，以及算上推理以后最省的 N 比只算训练时小多少"
      params={[
        { key: 'l', label: 'ℓ（目标 loss）', min: 0, max: IA_LOSSES.length - 1, initial: IA_LOSS_INIT, format: (v) => IA_LOSSES[v].toFixed(1) },
        { key: 'dinf', label: 'D_inf（部署期间推理的 token 总数）', min: 0, max: IA_DINF.length - 1, initial: IA_DINF_INIT, format: (v) => IA_DINF_LABEL[v] },
      ]}
    >
      {({ l, dinf }) => (
        <>
          <InferenceCostPlot l={IA_LOSSES[l]} dinf={IA_DINF[dinf]} />
          <p className="icx__note">{`玩具的 loss 是 𝓛 = E + A/N^α + B/D^β，E = 2，α = β = 0.3，A、B 取成 N = 10⁹、D = 10¹⁰ 时两项各是 0.5，只算训练时最省的点每参数 10 个 token。loss 固定为 ℓ，N 越小要训练的 token 越多。训练每个 token 算 6N FLOPs，推理每个 token 算 2N（输入和输出的 token 都算）。两个圆点都画在合计那条曲线上。示意。`}</p>
        </>
      )}
    </Explorable>
  );
}
