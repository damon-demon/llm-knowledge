import {
  BL_B,
  BL_G,
  BL_NAMES,
  BL_PI,
  BL_R,
  BLX,
  blBX,
  blFmt,
  blGradient,
  blGroup,
  blGroupCurves,
  blGroupPath,
  blGX,
  blLoo,
  blMean,
  blMoments,
  blOptimal,
  blVarPath,
  blVec,
  blY,
} from '../../lib/baseline-advantage';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  b: number;
  G: number;
}

const ER = BL_PI.reduce((s, p, a) => s + p * BL_R[a], 0);
const B_STAR = blOptimal();
const V_NONE = blMoments(0).variance;
const V_ER = blMoments(ER).variance;
const V_STAR = blMoments(B_STAR).variance;

/**
 * 左边是只采一条回答、减去常数 b 时估计的方差（协方差矩阵的迹）随 b 的曲线：灰点是 b = E[R]，主色的点是方差最小的 b*，实心的大点是当前的 b。
 * 右边是采 G 条回答时的方差乘上 G：灰色的虚线是不减 baseline，灰色的实线是减去 E[R]（假设知道），主色的实线是留一，主色的虚线是减组均值；竖线是当前的 G。
 * 联动 key：var（曲线和当前 b 那一行读数 ↔ baseline_advantage.py 里算方差的一行）、bstar（b* 的点和读数 ↔ optimal_baseline 的 return）、
 * loo（留一的折线和读数 ↔ loo_advantages 的 return）、mean（组均值的折线和读数 ↔ mean_advantages 的 return）。
 */
export function BaselinePlot({ b, G }: Props) {
  const cur = blMoments(b);
  const curves = blGroupCurves();
  const loo = blGroup(G, blLoo);
  const mean = blGroup(G, blMean);
  const i = G - BL_G.MIN;
  return (
    <div className="blx" data-b={blFmt(b, 2)} data-g={G}>
      <Board width={BLX.W} height={BLX.H} label={`4 个候选回答、两个对：b = ${blFmt(b, 2)} 时单条回答的方差 ${blFmt(cur.variance, 4)}；G = ${G} 时留一的方差乘上 G 是 ${blFmt(G * loo.variance, 4)}`}>
        <text className="blx__title" x={BLX.LX0 - 26} y={12}>
          单条回答，减去常数 b
        </text>
        <text className="blx__title" x={BLX.RX0 - 26} y={12}>
          G 条回答（方差乘上 G）
        </text>
        {[BLX.LX0, BLX.RX0].map((x0) =>
          [0, 0.2, 0.4].map((t) => (
            <g key={`${x0}-${t}`}>
              <line className="blx__grid" x1={x0} y1={blY(t)} x2={x0 === BLX.LX0 ? BLX.LX1 : BLX.RX1} y2={blY(t)} />
              <text className="blx__tick" x={x0 - 4} y={blY(t) + 3} textAnchor="end">
                {String(t)}
              </text>
            </g>
          )),
        )}
        <line className="blx__axis" x1={BLX.LX0} y1={BLX.Y0} x2={BLX.LX1} y2={BLX.Y0} />
        <line className="blx__axis" x1={BLX.RX0} y1={BLX.Y0} x2={BLX.RX1} y2={BLX.Y0} />
        {[0, 0.5, 1].map((t) => (
          <text key={`b${t}`} className="blx__tick" x={blBX(t)} y={BLX.Y0 + 11} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="blx__tick" x={BLX.LX1} y={BLX.Y0 + 21} textAnchor="end">
          b
        </text>
        {[2, 4, 6, 8].map((t) => (
          <text key={`g${t}`} className="blx__tick" x={blGX(t)} y={BLX.Y0 + 11} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="blx__tick" x={BLX.RX1} y={BLX.Y0 + 21} textAnchor="end">
          G
        </text>
        <g className="blx__var" data-hl="var">
          <path className="blx__hit" d={blVarPath()} />
          <path className="blx__curve" d={blVarPath()} />
        </g>
        <circle className="blx__pt blx__pt--er" cx={blBX(ER)} cy={blY(V_ER)} r={2.5} />
        <text className="blx__tick" x={blBX(ER)} y={blY(V_ER) + 12} textAnchor="middle">
          E[R]
        </text>
        <g className="blx__star" data-hl="bstar">
          <circle className="blx__pt blx__pt--star" cx={blBX(B_STAR)} cy={blY(V_STAR)} r={3.5} />
          <text className="blx__lab" x={blBX(B_STAR) + 5} y={blY(V_STAR) - 6}>
            b*
          </text>
        </g>
        <circle className="blx__dot" cx={blBX(b)} cy={blY(cur.variance)} r={3.5} />
        <line className="blx__ref blx__ref--none" x1={BLX.RX0} y1={blY(V_NONE)} x2={BLX.RX1} y2={blY(V_NONE)} />
        <line className="blx__ref blx__ref--er" x1={BLX.RX0} y1={blY(V_ER)} x2={BLX.RX1} y2={blY(V_ER)} />
        <line className="blx__now" x1={blGX(G)} y1={BLX.Y1} x2={blGX(G)} y2={BLX.Y0} />
        <g className="blx__grp blx__grp--loo" data-hl="loo">
          <path className="blx__hit" d={blGroupPath(curves.loo)} />
          <path className="blx__curve" d={blGroupPath(curves.loo)} />
          <circle className="blx__gdot" cx={blGX(G)} cy={blY(curves.loo[i])} r={3} />
        </g>
        <g className="blx__grp blx__grp--mean" data-hl="mean">
          <path className="blx__hit" d={blGroupPath(curves.mean)} />
          <path className="blx__curve" d={blGroupPath(curves.mean)} />
          <circle className="blx__gdot" cx={blGX(G)} cy={blY(curves.mean[i])} r={3} />
        </g>
        <g className="blx__legend">
          <line className="blx__key blx__key--none" x1={BLX.LEGEND_X1} y1={BLX.LEGEND_Y1} x2={BLX.LEGEND_X1 + 14} y2={BLX.LEGEND_Y1} />
          <text x={BLX.LEGEND_X1 + 18} y={BLX.LEGEND_Y1 + 3}>
            不减 baseline
          </text>
          <line className="blx__key blx__key--er" x1={BLX.LEGEND_X1} y1={BLX.LEGEND_Y2} x2={BLX.LEGEND_X1 + 14} y2={BLX.LEGEND_Y2} />
          <text x={BLX.LEGEND_X1 + 18} y={BLX.LEGEND_Y2 + 3}>
            减去 E[R]（假设知道）
          </text>
          <line className="blx__key blx__key--loo" x1={BLX.LEGEND_X2} y1={BLX.LEGEND_Y1} x2={BLX.LEGEND_X2 + 14} y2={BLX.LEGEND_Y1} />
          <text x={BLX.LEGEND_X2 + 18} y={BLX.LEGEND_Y1 + 3}>
            留一（RLOO）
          </text>
          <line className="blx__key blx__key--mean" x1={BLX.LEGEND_X2} y1={BLX.LEGEND_Y2} x2={BLX.LEGEND_X2 + 14} y2={BLX.LEGEND_Y2} />
          <text x={BLX.LEGEND_X2 + 18} y={BLX.LEGEND_Y2 + 3}>
            减组均值
          </text>
        </g>
      </Board>
      <div className="blx__read mono">
        <p className="blx__row" data-hl="var">
          {`b = ${blFmt(b, 2)} 时单条回答的方差：`}
          <b data-v="var">{blFmt(cur.variance, 4)}</b>
          {'，期望 '}
          <b data-v="mean">{blVec(cur.mean)}</b>
          {'，和 b 无关'}
        </p>
        <p className="blx__row" data-hl="bstar">
          {`方差最小的 b* = `}
          <b data-v="bstar">{blFmt(B_STAR, 4)}</b>
          {`（E[R] = ${blFmt(ER, 1)}）：方差 `}
          <b data-v="vstar">{blFmt(V_STAR, 4)}</b>
          {`；b = E[R] 时 `}
          <b data-v="ver">{blFmt(V_ER, 4)}</b>
          {`，不减时 `}
          <b data-v="vnone">{blFmt(V_NONE, 4)}</b>
        </p>
        <p className="blx__row" data-hl="loo">
          {`G = ${G}，留一：期望 `}
          <b data-v="loomean">{blVec(loo.mean)}</b>
          {'，方差乘上 G 是 '}
          <b data-v="loo">{blFmt(G * loo.variance, 4)}</b>
        </p>
        <p className="blx__row" data-hl="mean">
          {`减组均值：期望是 ∇J 的 `}
          <b data-v="f">{`${G - 1}/${G}`}</b>
          {' 倍，方差乘上 G 是 '}
          <b data-v="meanv">{blFmt(G * mean.variance, 4)}</b>
          {`（留一的 (${G - 1}/${G})² 倍）`}
        </p>
      </div>
    </div>
  );
}

/** 拖动常数 baseline b 和组的大小 G，看单条回答的方差、方差最小的 b*、留一和减组均值（baseline-advantage 页「图示」） */
export default function BaselineExplorer() {
  const n = Math.round((BL_B.MAX - BL_B.MIN) / BL_B.STEP);
  return (
    <Explorable
      label="baseline 和方差：拖动常数 baseline b，看单条回答的估计的方差；拖动组的大小 G，看留一和减组均值的方差"
      params={[
        { key: 'b', label: '常数 baseline b', min: 0, max: n, initial: Math.round((BL_B.INIT - BL_B.MIN) / BL_B.STEP), format: (v) => blFmt(BL_B.MIN + v * BL_B.STEP, 2) },
        { key: 'G', label: '组的大小 G', min: BL_G.MIN, max: BL_G.MAX, initial: BL_G.INIT },
      ]}
    >
      {({ b, G }) => (
        <>
          <BaselinePlot b={+(BL_B.MIN + b * BL_B.STEP).toFixed(2)} G={G} />
          <p className="blx__note">
            {`一道题、4 个候选回答 ${BL_NAMES.join('、')}（一步生成完），softmax 策略的概率是 ${BL_PI.join('、')}，后两个回答对（reward 1）、前两个错（reward 0），E[R] = ${blFmt(ER, 1)}。估计是 (R(y) − b)∇log π(y)，梯度对 4 个 logit 求，∇J = ${blVec(blGradient())}；方差指协方差矩阵的迹（4 个分量的方差之和）。G 条回答独立同分布地采，估计是 (1/G) Σ Aᵢ∇log π(yᵢ)；G 条平均以后方差大约是单条的 1/G，乘上 G 才能和左边放在一起比。读数按每个回答被采到的次数枚举，精确算出。示意。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
