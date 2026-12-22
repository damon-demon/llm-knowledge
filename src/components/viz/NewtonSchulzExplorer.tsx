import { NS_INIT, NS_KMAX, NS_METHODS, NS_NORMED, NSX, nsCurveL, nsCurveR, nsIter, nsReadouts, nsxE, nsxL, nsxR, nsxY } from '../../lib/newton-schulz';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

/** 纵轴不标 0：右边的「0」会压住横轴最左的「10⁻⁴」 */
const Y_TICKS: readonly (readonly [number, string])[] = [
  [0.5, '0.5'],
  [1, '1'],
];
const L_TICKS: readonly (readonly [number, string])[] = [
  [0, '0'],
  [0.5, '0.5'],
  [1, '1'],
];
const R_TICKS: readonly (readonly [number, string])[] = [
  [-4, '10⁻⁴'],
  [-3, '10⁻³'],
  [-2, '10⁻²'],
  [-1, '10⁻¹'],
  [0, '1'],
];
const left = (method: number) => nsCurveL(method).map(([x, y]) => `${nsxL(x)},${nsxY(y)}`).join(' ');
const right = (method: number, k: number) => nsCurveR(method, k).map(([e, y]) => `${nsxE(e)},${nsxY(y)}`).join(' ');

/**
 * 左边：一步的多项式 p(σ)（当前方法实线、另一个方法虚线），点线是精确的正交化（都换成 1）。
 * 右边：归一化以后的 σ（对数刻度）走 k 步以后的值，底下的短线是 16 个奇异值归一化以后的位置，圆点是它们走 k 步以后的值。
 * 联动 key：norm（右边底下的短线和第一行读数 ↔ muon.py 里除以 Frobenius 范数的一行）、poly（左边当前方法的曲线和第二行读数 ↔ 一步的多项式那一行）、
 * iter（右边当前方法的曲线和圆点、第三行读数 ↔ 循环 k 次的那一行）。
 * 图例没有 key：「另一个方法」和「精确」不在任何一组里，点亮哪一组都变淡；「当前方法」讲两边的实线（poly、iter），「奇异值」讲圆点（iter），点亮的组里没有它讲的东西时变淡。
 */
export function NewtonSchulzPlot({ method, k }: { method: number; k: number }) {
  const rd = nsReadouts(method, k);
  const other = 1 - method;
  const bottom = NSX.PY + NSX.PH;
  const y1 = nsxY(1);
  const rug = bottom - NSX.RUG / 2;
  return (
    <div className="nsx" data-method={method} data-k={k}>
      <Board
        width={NSX.W}
        height={NSX.H}
        label={`${rd.method} Newton–Schulz、${k} 步：一步的 p′(0) = ${rd.slope}，p(1) = ${rd.p1}；${k} 步以后最小的奇异值 ${rd.min}，最大 ${rd.max}，离 1 最远 ${rd.err}`}
      >
        <text className="nsx__title" x={NSX.LX} y={NSX.PY - 6}>
          一步：σ 换成 p(σ)
        </text>
        <text className="nsx__title" x={NSX.RX} y={NSX.PY - 6}>
          {`走 ${k} 步以后的 16 个奇异值`}
        </text>
        {[NSX.LX, NSX.RX].map((x0) => (
          <g key={x0}>
            <rect className="nsx__frame" x={x0} y={NSX.PY} width={x0 === NSX.LX ? NSX.LW : NSX.RW} height={NSX.PH} />
            <line className="nsx__grid" x1={x0} y1={nsxY(0.5)} x2={x0 + (x0 === NSX.LX ? NSX.LW : NSX.RW)} y2={nsxY(0.5)} />
            {Y_TICKS.map(([v, s]) => (
              <text key={s} className="nsx__ytick" x={x0 - 3} y={nsxY(v) + 3} textAnchor="end">
                {s}
              </text>
            ))}
            <line className="nsx__exact" x1={x0} y1={y1} x2={x0 + (x0 === NSX.LX ? NSX.LW : NSX.RW)} y2={y1} />
          </g>
        ))}
        {L_TICKS.map(([x, s]) => (
          <text key={`l${s}`} className="nsx__tick" x={nsxL(x)} y={NSX.TICK_Y} textAnchor="middle">
            {s}
          </text>
        ))}
        {R_TICKS.map(([e, s]) => (
          <text key={`r${s}`} className="nsx__tick" x={nsxE(e)} y={NSX.TICK_Y} textAnchor="middle">
            {s}
          </text>
        ))}
        <text className="nsx__tick" x={NSX.LX + NSX.LW / 2} y={NSX.NAME_Y} textAnchor="middle">
          σ
        </text>
        <text className="nsx__tick" x={NSX.RX + NSX.RW / 2} y={NSX.NAME_Y} textAnchor="middle">
          归一化以后的 σ（对数刻度）
        </text>
        <polyline className="nsx__curve nsx__curve--other" points={left(other)} />
        <g className="nsx__poly" data-hl="poly">
          <polyline className="nsx__hitline" points={left(method)} />
          <polyline className="nsx__curve" points={left(method)} />
        </g>
        <polyline className="nsx__curve nsx__curve--other" points={right(other, k)} />
        <g className="nsx__norm" data-hl="norm">
          <line className="nsx__hitline" x1={nsxR(NS_NORMED[0])} y1={rug} x2={nsxR(NS_NORMED[15])} y2={rug} />
          {NS_NORMED.map((s, i) => (
            <line key={i} className="nsx__rug" x1={nsxR(s)} y1={bottom - NSX.RUG} x2={nsxR(s)} y2={bottom} />
          ))}
        </g>
        <g className="nsx__iter" data-hl="iter">
          <polyline className="nsx__hitline" points={right(method, k)} />
          <polyline className="nsx__curve" points={right(method, k)} />
          {NS_NORMED.map((s, i) => (
            <circle key={i} className="nsx__dot" cx={nsxR(s)} cy={nsxY(nsIter(s, method, k))} r={2.5} />
          ))}
        </g>
        <g className="nsx__key">
          <g className="nsx__pair nsx__pair--cur">
            <line className="nsx__swatch nsx__curve" x1={4} y1={NSX.LEGEND_Y - 3} x2={16} y2={NSX.LEGEND_Y - 3} />
            <text className="nsx__name" x={20} y={NSX.LEGEND_Y}>
              当前方法
            </text>
          </g>
          <g className="nsx__pair nsx__pair--other">
            <line className="nsx__swatch nsx__curve nsx__curve--other" x1={72} y1={NSX.LEGEND_Y - 3} x2={84} y2={NSX.LEGEND_Y - 3} />
            <text className="nsx__name" x={88} y={NSX.LEGEND_Y}>
              另一个方法
            </text>
          </g>
          <g className="nsx__pair nsx__pair--exact">
            <line className="nsx__swatch nsx__exact" x1={150} y1={NSX.LEGEND_Y - 3} x2={162} y2={NSX.LEGEND_Y - 3} />
            <text className="nsx__name" x={166} y={NSX.LEGEND_Y}>
              精确：都是 1
            </text>
          </g>
          <g className="nsx__pair nsx__pair--dot">
            <circle className="nsx__swatch nsx__dot" cx={246} cy={NSX.LEGEND_Y - 3} r={2.5} />
            <text className="nsx__name" x={252} y={NSX.LEGEND_Y}>
              奇异值（走 k 步以后）
            </text>
          </g>
        </g>
      </Board>
      <div className="nsx__read">
        <p className="nsx__row-read" data-hl="norm">
          {'除以 Frobenius 范数 '}
          <b data-v="fro">{rd.fro}</b>
          {' 以后，奇异值从 '}
          <b data-v="smin">{rd.smin}</b>
          {' 到 '}
          <b data-v="smax">{rd.smax}</b>
        </p>
        <p className="nsx__row-read" data-hl="poly">
          {'一步 p(σ) = '}
          <b data-v="coef">{rd.coef}</b>
          {'，p′(0) = '}
          <b data-v="slope">{rd.slope}</b>
          {'，p(1) = '}
          <b data-v="p1">{rd.p1}</b>
        </p>
        <p className="nsx__row-read" data-hl="iter">
          {`走 ${k}\u00a0步以后：最小 `}
          <b data-v="min">{rd.min}</b>
          {'，最大 '}
          <b data-v="max">{rd.max}</b>
          {'，离 1 最远 '}
          <b data-v="err">{rd.err}</b>
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：方法、步数；导出给单元测试核对 */
export const NS_PARAMS = [
  { key: 'm', label: '方法', min: 0, max: 1, initial: NS_INIT.method, format: (v: number) => NS_METHODS[v] },
  { key: 'k', label: '步数 k', min: 0, max: NS_KMAX, initial: NS_INIT.k, format: (v: number) => `${v}` },
];

export default function NewtonSchulzExplorer() {
  return (
    <Explorable label="Newton–Schulz 迭代：切换三次和五次的多项式、拖动步数，看奇异值怎样被推向 1" params={NS_PARAMS}>
      {({ m, k }) => (
        <>
          <NewtonSchulzPlot method={m} k={k} />
          <p className="nsx__note">
            示意：一个矩阵的 16 个奇异值从 10⁻³ 到 1 按对数均匀取，先除以 Frobenius 范数（右边底下的短线），再走 k 步 Newton–Schulz 迭代。每一步把每个奇异值 σ 换成 p(σ) = aσ + bσ³ + cσ⁵（左边），奇异向量不变，所以只看奇异值就够了；精确的正交化把它们都换成 1（点线）。三次的系数 (1.5, −0.5, 0) 是经典的迭代，五次的 (3.4445, −4.7750, 2.0315) 是 Keller Jordan 的博客和 torch 2.12.0、2.15.0 的 torch.optim.Muon 的默认值。图里的数都在 float64 里精确算出，torch 实际在 bfloat16 里算。
          </p>
        </>
      )}
    </Explorable>
  );
}
