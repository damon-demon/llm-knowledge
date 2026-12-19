import {
  SL_BUDGET_LABEL,
  SL_BUDGETS,
  SL_EXP_INIT,
  SL_EXPS,
  SLX,
  slFmt,
  slLoss,
  slParams,
  slSig,
  slStats,
  slxCurve,
  slxCX,
  slxCY,
  slxX,
  slxY,
} from '../../lib/scaling-law';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  alpha: number;
  beta: number;
}

const N_TICKS = [7, 8, 9, 10, 11];
const L_TICKS = [2, 3, 4];
const C_TICKS = [19, 20, 21, 22];
const NOPT_TICKS = [8, 9, 10, 11];
const SUP: Record<string, string> = { '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
/** 10 的 k 次方写成 10ᵏ */
const pow10 = (k: number) => `10${[...String(k)].map((d) => SUP[d]).join('')}`;
/** 第一行图例：「算力 C：」后面四段短线，颜色越浓预算越大 */
const KEY1 = { X: 4, LABEL_W: 46, STEP: 70 } as const;

/**
 * 上图是四个算力预算的 IsoFLOP 曲线：横轴 log₁₀ N，纵轴 loss，D = C/(6N)。主色，颜色越浓预算越大；小点是取的 7 个模型，警示色的圆点是抛物线的顶点。
 * 下图是四个顶点的 log₁₀ N 对 log₁₀ C 和拟合的直线（主色）。
 * 联动 key：loss（四条曲线和第一行图例 ↔ scaling_laws.py 里 chinchilla_loss 的 return）、iso（上下两图的顶点、第二行图例的圆点和每参数 token 数的读数 ↔ isoflop_minimum 的 return）、
 * fit（拟合的直线、它的图例和斜率的读数 ↔ fit_power_law 的 return）、opt（闭式解 a 的读数 ↔ compute_optimal 里算 a 的那一行）。
 */
export function ScalingLawPlot({ alpha, beta }: Props) {
  const p = slParams(alpha, beta);
  const st = slStats(alpha, beta);
  const base = SLX.TOP + SLX.PH;
  const base2 = SLX.TOP2 + SLX.PH2;
  const logC = SL_BUDGETS.map((C) => Math.log10(C));
  const mean = (xs: number[]) => xs.reduce((s, x) => s + x, 0) / xs.length;
  const mx = mean(logC);
  const my = mean(st.vertices.map((v) => v.logN));
  const fitAt = (x: number) => my + st.slope * (x - mx);
  const fitPath = `M${slxCX(logC[0])},${slxCY(fitAt(logC[0]))} L${slxCX(logC[3])},${slxCY(fitAt(logC[3]))}`;
  return (
    <div className="slx" data-alpha={slFmt(alpha, 2)} data-beta={slFmt(beta, 2)}>
      <Board width={SLX.W} height={SLX.H} label={`α = ${slFmt(alpha, 2)}、β = ${slFmt(beta, 2)}：IsoFLOP 最低点拟合的斜率 ${slFmt(st.slope)}，闭式解 β/(α + β) = ${slFmt(st.a)}`}>
        <g className="slx__key" data-hl="loss">
          <text className="slx__name" x={KEY1.X} y={13}>
            算力 C：
          </text>
          {SL_BUDGET_LABEL.map((lab, i) => (
            <g key={i} className={`slx__c slx__c--${i}`}>
              <line className="slx__line" x1={KEY1.X + KEY1.LABEL_W + KEY1.STEP * i} y1={10} x2={KEY1.X + KEY1.LABEL_W + KEY1.STEP * i + 14} y2={10} />
              <text className="slx__name" x={KEY1.X + KEY1.LABEL_W + KEY1.STEP * i + 18} y={13}>
                {lab}
              </text>
            </g>
          ))}
        </g>
        <line className="slx__axis" x1={SLX.X0} y1={base} x2={SLX.X1} y2={base} />
        <line className="slx__axis" x1={SLX.X0} y1={SLX.TOP} x2={SLX.X0} y2={base} />
        {L_TICKS.map((t) => (
          <text key={t} className="slx__tick" x={SLX.X0 - 4} y={slxY(t) + 3} textAnchor="end">
            {String(t)}
          </text>
        ))}
        <text className="slx__tick" x={SLX.X0 - 4} y={SLX.TOP + 3} textAnchor="end">
          loss
        </text>
        {st.points.map((pt, i) => {
          const d = slxCurve(p, SL_BUDGETS[i], pt.logN[0], pt.logN[pt.logN.length - 1]);
          return (
            <g key={i} className={`slx__curve slx__c slx__c--${i}`} data-hl="loss" data-c={i}>
              <path className="slx__line" d={d} />
              <path className="slx__hit" d={d} />
            </g>
          );
        })}
        {st.points.map((pt, i) => (
          <g key={i} className="slx__pts" data-c={i}>
            {pt.logN.map((x, j) => (
              <circle key={j} className="slx__pt" cx={slxX(x)} cy={slxY(pt.loss[j])} r={1.6} />
            ))}
          </g>
        ))}
        {st.vertices.map((v, i) => (
          <circle key={i} className="slx__vtx" cx={slxX(v.logN)} cy={slxY(slLoss(p, v.N, v.D))} r={3.5} data-hl="iso" data-c={i} />
        ))}
        {N_TICKS.map((t) => (
          <text key={t} className="slx__tick" x={slxX(t)} y={base + 12} textAnchor="middle">
            {pow10(t)}
          </text>
        ))}
        <text className="slx__tick" x={SLX.X1} y={base + 25} textAnchor="end">
          参数量 N
        </text>
        <g className="slx__key" data-hl="iso">
          <circle className="slx__vtx" cx={SLX.X0 + 5} cy={183} r={3.5} />
          <text className="slx__name" x={SLX.X0 + 14} y={187}>
            IsoFLOP 的最低点
          </text>
        </g>
        <g className="slx__key slx__key--fit" data-hl="fit">
          <line className="slx__line" x1={SLX.X0 + 134} y1={183} x2={SLX.X0 + 148} y2={183} />
          <text className="slx__name" x={SLX.X0 + 152} y={187}>
            最小二乘拟合的直线
          </text>
        </g>
        <line className="slx__axis" x1={SLX.X0} y1={base2} x2={SLX.X1} y2={base2} />
        <line className="slx__axis" x1={SLX.X0} y1={SLX.TOP2} x2={SLX.X0} y2={base2} />
        {NOPT_TICKS.map((t) => (
          <text key={t} className="slx__tick" x={SLX.X0 - 4} y={slxCY(t) + 3} textAnchor="end">
            {pow10(t)}
          </text>
        ))}
        <text className="slx__tick" x={SLX.X0 + 4} y={SLX.TOP2 + 9}>
          最低点的 N
        </text>
        <g className="slx__fit" data-hl="fit">
          <path className="slx__line" d={fitPath} />
          <path className="slx__hit" d={fitPath} />
        </g>
        {st.vertices.map((v, i) => (
          <circle key={i} className="slx__vtx" cx={slxCX(logC[i])} cy={slxCY(v.logN)} r={3.5} data-hl="iso" data-c={i} />
        ))}
        {C_TICKS.map((t) => (
          <text key={t} className="slx__tick" x={slxCX(t)} y={base2 + 12} textAnchor="middle">
            {pow10(t)}
          </text>
        ))}
        <text className="slx__tick" x={SLX.X1} y={base2 + 25} textAnchor="end">
          算力 C（FLOPs）
        </text>
      </Board>
      <div className="slx__read">
        <p className="slx__row" data-hl="fit">
          {'最低点的 log N 对 log C 拟合的斜率：'}
          <b data-v="slope">{slFmt(st.slope)}</b>
        </p>
        <p className="slx__row" data-hl="opt">
          {'闭式解的指数 a = β/(α + β)：'}
          <b data-v="a">{slFmt(st.a)}</b>
        </p>
        <p className="slx__row" data-hl="iso">
          {'最低点的每参数 token 数（算力从小到大）：'}
          {st.vertices.map((v, i) => (
            <span key={i}>
              {i > 0 ? '、' : ''}
              <b data-v={`tpp-${i}`}>{slSig(v.tpp)}</b>
            </span>
          ))}
        </p>
      </div>
    </div>
  );
}

export default function ScalingLawExplorer() {
  return (
    <Explorable
      label="玩具 loss 的两个指数：拖动 α 和 β，看四个算力预算的 IsoFLOP 曲线和最低点、最低点的参数量随算力变化的斜率和每参数的 token 数"
      params={[
        { key: 'alpha', label: 'α（参数量那一项的指数）', min: 0, max: SL_EXPS.length - 1, initial: SL_EXP_INIT, format: (v) => slFmt(SL_EXPS[v], 2) },
        { key: 'beta', label: 'β（数据量那一项的指数）', min: 0, max: SL_EXPS.length - 1, initial: SL_EXP_INIT, format: (v) => slFmt(SL_EXPS[v], 2) },
      ]}
    >
      {({ alpha, beta }) => (
        <>
          <ScalingLawPlot alpha={SL_EXPS[alpha]} beta={SL_EXPS[beta]} />
          <p className="slx__note">{`玩具的 loss 是 𝓛 = E + A/N^α + B/D^β，N 是总参数量，D 是训练 token 数，算力 C = 6ND。E = 2，A、B 取成 N = 10⁹、D = 10¹⁰ 时两项各是 0.5；α、β 是示意值，不是哪篇论文的拟合值。每个预算在 log N 上每 1/4 个数量级取一个模型，取 loss 最低的和两边各 3 个，对 log N 拟合抛物线，顶点当作这个预算的最优 N。示意。`}</p>
        </>
      )}
    </Explorable>
  );
}
