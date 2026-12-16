import { crossings, curvePath, passRate, RS, RS_PROBES, RS_R0, RS_REF, rsFmt, rsFmt3, rsFmtC, rsX, rsY, type Recipe } from '../../lib/rl-scaling';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const X_TICKS = [100, 1000, 10000, 100000];
const Y_TICKS = [0, 0.2, 0.4, 0.6, 0.8];

/** 交点的读数，以及交点前后哪条 recipe 领先 */
function crossText(p: Recipe): { cross: string; lead: string } {
  const lead = (c: number) => (passRate(c, p) > passRate(c, RS_REF) ? '甲' : '乙');
  const xs = crossings(p, RS_REF);
  if (xs.length === 0) return { cross: '100 到 100k 之间不相交', lead: `，${lead(100000)}一直领先` };
  if (xs.length === 1) return { cross: `约 ${rsFmtC(xs[0])} GPU 小时`, lead: `；之前${lead(100)}领先，之后${lead(100000)}领先` };
  return { cross: `约 ${xs.map(rsFmtC).join(' 和 ')} GPU 小时`, lead: `；100k 时${lead(100000)}领先` };
}

/**
 * 横轴是 log 算力（GPU 小时），纵轴是通过率。主色实线是 recipe 甲（滑块控制），灰线是固定的 recipe 乙；
 * 主色虚线是甲的渐近值 A，竖的点线和圆点标出甲拿到一半提升的 C_mid；小圆圈是两条曲线的交点。
 * 联动 key：curve（甲的曲线）、asym（甲的渐近线和读数）、mid（C_mid 的标记和读数） ↔ rl_scaling.py 里对应的行。
 */
export function ScalingCurves({ a, b, cMid }: Recipe) {
  const p: Recipe = { a, b, cMid };
  const half = RS_R0 + (a - RS_R0) / 2;
  const { cross, lead } = crossText(p);
  return (
    <div className="rsc" data-a={a.toFixed(2)}>
      <Board width={RS.W} height={RS.H} label={`recipe 甲：A = ${a.toFixed(2)}，B = ${b.toFixed(1)}，C_mid = ${rsFmtC(cMid)} GPU 小时；recipe 乙：A = ${RS_REF.a}，B = ${RS_REF.b}，C_mid = ${rsFmtC(RS_REF.cMid)}`}>
        {Y_TICKS.map((t) => (
          <g key={`y${t}`}>
            <line className="rsc__grid" x1={RS.X0} y1={rsY(t)} x2={RS.X1} y2={rsY(t)} />
            <text className="rsc__tick" x={RS.X0 - 4} y={rsY(t) + 3} textAnchor="end">
              {t.toFixed(1)}
            </text>
          </g>
        ))}
        {X_TICKS.map((c) => (
          <text key={`x${c}`} className="rsc__tick" x={rsX(c)} y={RS.Y0 + 12} textAnchor="middle">
            {rsFmtC(c)}
          </text>
        ))}
        <line className="rsc__axis" x1={RS.X0} y1={RS.Y0} x2={RS.X1} y2={RS.Y0} />
        <line className="rsc__axis" x1={RS.X0} y1={RS.Y0} x2={RS.X0} y2={RS.Y1} />
        <text className="rsc__tick" x={RS.X1} y={RS.Y0 + 26} textAnchor="end">
          GPU 小时（对数轴）
        </text>
        <path className="rsc__curve rsc__curve--ref" d={curvePath(RS_REF)} />
        <text className="rsc__name" x={RS.X1 + 4} y={rsY(passRate(100000, RS_REF)) + 3}>
          乙
        </text>
        <line className="rsc__asym" data-hl="asym" x1={RS.X0} y1={rsY(a)} x2={RS.X1} y2={rsY(a)} />
        <g className="rsc__mid" data-hl="mid">
          <line className="rsc__midline" x1={rsX(cMid)} y1={RS.Y0} x2={rsX(cMid)} y2={rsY(half)} />
          <circle className="rsc__dot" cx={rsX(cMid)} cy={rsY(half)} r={3.5} />
        </g>
        <path className="rsc__curve rsc__curve--p" data-hl="curve" d={curvePath(p)} />
        <text className="rsc__name rsc__name--p" x={RS.X1 + 4} y={rsY(passRate(100000, p)) + 3}>
          甲
        </text>
        {crossings(p, RS_REF).map((c) => (
          <circle key={c} className="rsc__cross" cx={rsX(c)} cy={rsY(passRate(c, p))} r={4} />
        ))}
      </Board>
      <div className="rsc__read mono">
        {RS_PROBES.map((c) => (
          <p key={c} data-rsc={rsFmtC(c)}>
            {`${rsFmtC(c)} GPU 小时：甲 `}
            <b data-v={`p-${rsFmtC(c)}`}>{rsFmt(passRate(c, p))}</b>
            {'，乙 '}
            <b data-v={`q-${rsFmtC(c)}`}>{rsFmt(passRate(c, RS_REF))}</b>
          </p>
        ))}
        <p data-rsc="cross">
          {'交点：'}
          <b data-v="cross">{cross}</b>
          <span data-v="lead">{lead}</span>
        </p>
        <p className="rsc__row" data-rsc="asym" data-hl="asym">
          {`甲的渐近值 A = ${a.toFixed(2)}，乙的是 ${RS_REF.a.toFixed(2)}`}
        </p>
        <p className="rsc__row" data-rsc="mid" data-hl="mid">
          {`C_mid = ${rsFmtC(cMid)} GPU 小时：甲拿到一半的提升，通过率 `}
          <b data-v="half">{rsFmt3(half)}</b>
        </p>
      </div>
    </div>
  );
}

/** 拖动 recipe 甲的 A、B、C_mid，和固定的 recipe 乙比较（rl-scaling 页「图示」） */
export default function ScalingCurveExplorer() {
  return (
    <Explorable
      label="RL 的算力曲线：拖动 recipe 甲的渐近值 A、指数 B 和中点 C_mid，和固定的 recipe 乙比较"
      params={[
        { key: 'a', label: 'A', min: 40, max: 80, initial: 65, format: (v) => (v / 100).toFixed(2) },
        { key: 'b', label: 'B', min: 5, max: 30, initial: 15, format: (v) => (v / 10).toFixed(1) },
        { key: 'm', label: 'C_mid', min: 25, max: 45, initial: 35, format: (v) => rsFmtC(10 ** (v / 10)) },
      ]}
    >
      {({ a, b, m }) => (
        <>
          <ScalingCurves a={a / 100} b={b / 10} cMid={10 ** (m / 10)} />
          <p className="rsc__note">
            曲线是 ScaleRL 的式 1：R(C) = R0 + (A − R0) / (1 + (C_mid / C)^B)，R0 = 0.2。A 是渐近通过率，B 越大曲线越陡，C_mid 是拿到一半提升（A − R0 的一半）时的算力。乙固定为 A = 0.55、B = 2、C_mid = 1k。两条 recipe 的数都是示意。
          </p>
        </>
      )}
    </Explorable>
  );
}
