import { EDX, EDX_EPOCH_INIT, EDX_EPOCHS, EDX_RSTAR_INIT, EDX_RSTARS, edCeiling, edEffective, edReadouts, edRepeats, edxCurve, edxX, edxY } from '../../lib/effective-data';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  epochs: number;
  rStar: number;
}

const TICKS = [1, 2, 4, 8, 16, 32, 64];
const ROW1 = 12;
const ROW2 = 27;

/**
 * 横轴是 epoch 数，纵轴是以独有 token 数 U_D 为单位的 token 数，都是对数轴。灰色的对角线是原始 token 数 D/U_D（等于 epoch 数），
 * 主色的曲线是有效数据量 D′/U_D，虚线是它的上限 1 + R_D*；竖的细线和两个点标出滑块选的 epoch 数。
 * 联动 key：raw（对角线、它的点、图例和读数 ↔ data_constrained_scaling.py 里 raw_tokens 的 return）、eff（曲线、它的点、图例和读数 ↔ effective_data 的 return）、
 * cap（虚线、图例和读数 ↔ max_effective 的 return）、marg（读数 ↔ marginal_value 的 return）。
 */
export function EffectiveDataPlot({ epochs, rStar }: Props) {
  const rd = edReadouts(epochs, rStar);
  const eff = edEffective(edRepeats(epochs), rStar);
  const cap = edCeiling(rStar);
  const base = EDX.TOP + EDX.PH;
  const curve = edxCurve(rStar);
  const diag = `M${edxX(1)},${edxY(1)} L${edxX(EDX.MAX)},${edxY(EDX.MAX)}`;
  return (
    <div className="edx" data-epochs={epochs} data-rstar={rStar}>
      <Board width={EDX.W} height={EDX.H} label={`训 ${epochs} 遍、R_D* = ${rStar}：原始 token 是 ${rd.raw} 倍 U_D，有效数据 ${rd.eff} 倍 U_D（原始的 ${rd.ratio}），最后一遍的 token 值 ${rd.marg} 个新 token`}>
        <g className="edx__key" data-hl="raw">
          <line className="edx__raw-line" x1={4} y1={ROW1 - 3} x2={18} y2={ROW1 - 3} />
          <text className="edx__name" x={22} y={ROW1}>
            原始 token（全当新数据）
          </text>
        </g>
        <g className="edx__key" data-hl="eff">
          <line className="edx__eff-line" x1={176} y1={ROW1 - 3} x2={190} y2={ROW1 - 3} />
          <text className="edx__name" x={194} y={ROW1}>
            有效数据 D′
          </text>
        </g>
        <g className="edx__key" data-hl="cap">
          <line className="edx__cap" x1={4} y1={ROW2 - 3} x2={18} y2={ROW2 - 3} />
          <text className="edx__name" x={22} y={ROW2}>
            上限 (1 + R_D*)·U_D
          </text>
        </g>
        <line className="edx__axis" x1={EDX.X0} y1={base} x2={EDX.X1} y2={base} />
        <line className="edx__axis" x1={EDX.X0} y1={EDX.TOP} x2={EDX.X0} y2={base} />
        {TICKS.map((t) => (
          <text key={`y${t}`} className="edx__tick" x={EDX.X0 - 4} y={edxY(t) + 3} textAnchor="end">
            {String(t)}
          </text>
        ))}
        {TICKS.map((t) => (
          <text key={`x${t}`} className="edx__tick" x={edxX(t)} y={base + 11} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="edx__tick" x={EDX.X1} y={base + 25} textAnchor="end">
          横轴 epoch 数，纵轴 token 数 ÷ U_D
        </text>
        <line className="edx__guide" x1={edxX(epochs)} y1={EDX.TOP} x2={edxX(epochs)} y2={base} />
        <g className="edx__capline" data-hl="cap">
          <line className="edx__cap" x1={EDX.X0} y1={edxY(cap)} x2={EDX.X1} y2={edxY(cap)} />
          <rect className="edx__hitbox" x={EDX.X0} y={edxY(cap) - 4} width={EDX.X1 - EDX.X0} height={8} />
        </g>
        <g className="edx__diag" data-hl="raw">
          <path className="edx__raw-line" d={diag} />
          <path className="edx__hit" d={diag} />
        </g>
        <g className="edx__curve" data-hl="eff">
          <path className="edx__eff-line" d={curve} />
          <path className="edx__hit" d={curve} />
        </g>
        <circle className="edx__dot edx__dot--raw" cx={edxX(epochs)} cy={edxY(epochs)} r={3} data-hl="raw" />
        <circle className="edx__dot edx__dot--eff" cx={edxX(epochs)} cy={edxY(eff)} r={3.5} data-hl="eff" />
      </Board>
      <div className="edx__read">
        <p className="edx__row">
          {'重复的次数 R_D = epoch 数 − 1：'}
          <b data-v="rep">{rd.rep}</b>
        </p>
        <p className="edx__row" data-hl="raw">
          {'原始 token 数 D：'}
          <b data-v="raw">{rd.raw}</b>
          {' 倍 U_D'}
        </p>
        <p className="edx__row" data-hl="eff">
          {'有效数据量 D′：'}
          <b data-v="eff">{rd.eff}</b>
          {' 倍 U_D，是原始的 '}
          <b data-v="ratio">{rd.ratio}</b>
        </p>
        <p className="edx__row" data-hl="marg">
          {'最后一遍里一个 token 值 e'}
          <sup>−R_D/R_D*</sup>
          {' = '}
          <b data-v="marg">{rd.marg}</b>
          {' 个新 token'}
        </p>
        <p className="edx__row" data-hl="cap">
          {'重复无穷多遍的上限：'}
          <b data-v="cap">{rd.cap}</b>
          {' 倍 U_D'}
        </p>
      </div>
    </div>
  );
}

export default function EffectiveDataExplorer() {
  return (
    <Explorable
      label="重复的数据值多少：拖动训练的遍数和常数 R_D*，看有效数据量 D′、它占原始 token 的比例、最后一遍里一个 token 的价值和 D′ 的上限"
      params={[
        { key: 'e', label: 'epoch 数（同一份数据训几遍）', min: 0, max: EDX_EPOCHS.length - 1, initial: EDX_EPOCH_INIT, format: (v) => String(EDX_EPOCHS[v]) },
        { key: 's', label: 'R_D*（重复的价值衰减得多慢）', min: 0, max: EDX_RSTARS.length - 1, initial: EDX_RSTAR_INIT, format: (v) => String(EDX_RSTARS[v]) },
      ]}
    >
      {({ e, s }) => (
        <>
          <EffectiveDataPlot epochs={EDX_EPOCHS[e]} rStar={EDX_RSTARS[s]} />
          <p className="edx__note">
            {'按 Muennighoff 等的式 5 算：D′ = U_D + U_D·R_D*·(1 − e'}
            <sup>−R_D/R_D*</sup>
            {')，U_D 是独有的 token 数，R_D 是第一遍之后又重复的次数。初值 R_D* = 15.4 是论文的拟合值。示意：只画了有效数据量这一个式子，不是在某个模型上量的 loss。'}
          </p>
        </>
      )}
    </Explorable>
  );
}
