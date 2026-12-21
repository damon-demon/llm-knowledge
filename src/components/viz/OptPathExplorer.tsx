import {
  OP_BC_NAMES,
  OP_BETA,
  OP_ETAS,
  OP_H,
  OP_INIT,
  OP_KAPPAS,
  OP_KEYS,
  OP_METHODS,
  OP_STEPS,
  OP_X0,
  OP_Y0,
  OPX,
  opLossRatios,
  opPath,
  opReadouts,
  opxLoss,
  opxStep,
  opxX,
  opxY,
} from '../../lib/opt-path';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

/** 等高线：x 方向半轴 0.2、0.4、0.6 的三个椭圆，y 方向半轴是它除以 √κ */
const RADII = [0.2, 0.4, 0.6];
const X_TICKS = [-1, 0, 1];
const Y_TICKS = [0.5, 0, -0.5];
const L_TICKS: readonly (readonly [number, string])[] = [
  [1, '1'],
  [0.01, '1%'],
  [1e-4, '10⁻⁴'],
  [1e-8, '10⁻⁸'],
];
const S_TICKS = [0, 25, 50];
const LH = (OPX.TOP - OPX.BOT) * OPX.DEC;
const PW = 2 * OPX.XR * OPX.S;
const PH = 2 * OPX.YR * OPX.S;
const pathPoints = (p: number[][]) => p.map((q) => `${opxX(q[0])},${opxY(q[1])}`).join(' ');
const lossPoints = (r: number[]) => r.map((x, t) => `${opxStep(t)},${opxLoss(x)}`).join(' ');

/**
 * 左边：病态二次 f = ½(h_x x² + h_y y²) 的等高线和当前方法从 (−1, 0.5) 走 50 步的轨迹；Adam 时第 1 步另画一段。
 * 右边：每一步的 loss 除以起点的 loss（对数轴），实线是当前方法，虚线是同样 κ、η 下的 SGD。
 * 联动 key：momentum / adam（按方法：轨迹、实线和第一行读数 ↔ adam.py 里 sgd_momentum_step / adam_step 的 return）、
 * bias（只在 Adam 时：第 1 步那一段和第三行读数 ↔ adam_step 里偏差修正的两行）；第二行读数没有 key。
 */
export function PathPlot({ method, ki, ei, bc }: { method: number; ki: number; ei: number; bc: number }) {
  const kappa = OP_KAPPAS[ki];
  const lr = OP_ETAS[ei];
  const rd = opReadouts(method, kappa, lr, bc);
  const path = opPath(method, kappa, lr, bc);
  const loss = opLossRatios(method, kappa, lr, bc);
  const ref = opLossRatios(0, kappa, lr, bc);
  const adam = method === 2;
  const cx = opxX(0);
  const cy = opxY(0);
  return (
    <div className="opx" data-method={method} data-kappa={kappa} data-eta={lr} data-bc={bc}>
      <Board
        width={OPX.W}
        height={OPX.H}
        label={`${rd.name}、κ = ${kappa}、η = ${lr}${adam ? `、偏差修正${OP_BC_NAMES[bc]}` : ''}：${OP_STEPS} 步后 loss 是起点的 ${rd.ratio}，${rd.first === null ? `${OP_STEPS} 步内都没有低于 1%` : `第一次低于 1% 在第 ${rd.first} 步`}`}
      >
        <text className="opx__title" x={OPX.PX} y={OPX.PY - 6}>
          轨迹（x 平、y 陡）
        </text>
        <text className="opx__title" x={OPX.LX} y={OPX.PY - 6}>
          loss ÷ 起点的 loss
        </text>
        <rect className="opx__frame" x={OPX.PX} y={OPX.PY} width={PW} height={PH} />
        {RADII.map((a) => (
          <ellipse key={a} className="opx__contour" cx={cx} cy={cy} rx={Number((a * OPX.S).toFixed(2))} ry={Number(((a / Math.sqrt(kappa)) * OPX.S).toFixed(2))} />
        ))}
        <line className="opx__min" x1={cx - 4} y1={cy} x2={cx + 4} y2={cy} />
        <line className="opx__min" x1={cx} y1={cy - 4} x2={cx} y2={cy + 4} />
        {X_TICKS.map((x) => (
          <text key={x} className="opx__tick" x={opxX(x)} y={OPX.TICK_Y} textAnchor="middle">
            {x < 0 ? `−${-x}` : String(x)}
          </text>
        ))}
        {Y_TICKS.map((y) => (
          <text key={y} className="opx__ytick" x={OPX.PX - 3} y={opxY(y) + 3} textAnchor="end">
            {y < 0 ? `−${-y}` : String(y)}
          </text>
        ))}
        <g className="opx__walk" data-hl={rd.key}>
          <polyline className="opx__hitline" points={pathPoints(path)} />
          <polyline className="opx__path" points={pathPoints(path)} />
          <circle className="opx__end" cx={opxX(path[OP_STEPS][0])} cy={opxY(path[OP_STEPS][1])} r={2.5} />
        </g>
        {adam && (
          <g className="opx__first" data-hl="bias">
            <line className="opx__hitline" x1={opxX(path[0][0])} y1={opxY(path[0][1])} x2={opxX(path[1][0])} y2={opxY(path[1][1])} />
            <line className="opx__step1" x1={opxX(path[0][0])} y1={opxY(path[0][1])} x2={opxX(path[1][0])} y2={opxY(path[1][1])} />
          </g>
        )}
        <circle className="opx__start" cx={opxX(OP_X0)} cy={opxY(OP_Y0)} r={2.5} />
        <rect className="opx__frame" x={OPX.LX} y={OPX.PY} width={OPX.LW} height={LH} />
        {L_TICKS.map(([r, s]) => (
          <g key={s}>
            <line className={r === 0.01 ? 'opx__grid opx__grid--1pc' : 'opx__grid'} x1={OPX.LX} y1={opxLoss(r)} x2={OPX.LX + OPX.LW} y2={opxLoss(r)} />
            <text className="opx__ytick" x={OPX.LX - 3} y={opxLoss(r) + 3} textAnchor="end">
              {s}
            </text>
          </g>
        ))}
        {S_TICKS.map((t) => (
          <text key={t} className="opx__tick" x={opxStep(t)} y={OPX.TICK_Y} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="opx__tick" x={OPX.LX + OPX.LW / 2} y={OPX.TICK_Y + 11} textAnchor="middle">
          步数
        </text>
        <polyline className="opx__loss opx__loss--ref" points={lossPoints(ref)} />
        <g className="opx__curve" data-hl={rd.key}>
          <polyline className="opx__hitline" points={lossPoints(loss)} />
          <polyline className="opx__loss" points={lossPoints(loss)} />
        </g>
        <g className="opx__key">
          <line className="opx__swatch opx__path" x1={4} y1={OPX.LEGEND_Y - 3} x2={16} y2={OPX.LEGEND_Y - 3} />
          <text className="opx__name" x={20} y={OPX.LEGEND_Y}>
            当前方法
          </text>
          <line className="opx__swatch opx__loss opx__loss--ref" x1={74} y1={OPX.LEGEND_Y - 3} x2={86} y2={OPX.LEGEND_Y - 3} />
          <text className="opx__name" x={90} y={OPX.LEGEND_Y}>
            SGD（同样的 κ、η）
          </text>
          <circle className="opx__swatch opx__start" cx={198} cy={OPX.LEGEND_Y - 3} r={2.5} />
          <text className="opx__name" x={204} y={OPX.LEGEND_Y}>
            起点
          </text>
          <line className="opx__swatch opx__min" x1={236} y1={OPX.LEGEND_Y - 3} x2={244} y2={OPX.LEGEND_Y - 3} />
          <line className="opx__swatch opx__min" x1={240} y1={OPX.LEGEND_Y - 7} x2={240} y2={OPX.LEGEND_Y + 1} />
          <text className="opx__name" x={248} y={OPX.LEGEND_Y}>
            最低点
          </text>
        </g>
      </Board>
      <div className="opx__read">
        <p className="opx__row-read" data-hl={rd.key}>
          {`${rd.name}：${OP_STEPS} 步后 loss 是起点的 `}
          <b data-v="ratio">{rd.ratio}</b>
          {rd.first === null ? '，' : '，第一次低于 1% 在 '}
          <b data-v="first">{rd.first === null ? `${OP_STEPS}\u00a0步内都没有` : `第\u00a0${rd.first}\u00a0步`}</b>
          {rd.first === null ? '低于 1%' : ''}
        </p>
        <p className="opx__row-read">
          {'SGD（同样的 κ、η，虚线）：50 步后是起点的 '}
          <b data-v="sgd">{rd.sgd}</b>
        </p>
        <p className="opx__row-read" data-hl={adam ? 'bias' : undefined}>
          {'第 1 步：x 走了 '}
          <b data-v="dx">{rd.dx}</b>
          {'，y 走了 '}
          <b data-v="dy">{rd.dy}</b>
          {adam ? `（都是 η 的 ${rd.times}\u00a0倍）` : '（η 乘上起点的梯度）'}
        </p>
      </div>
    </div>
  );
}

/** 四个滑块：方法、κ、学习率 η、偏差修正（只对 Adam 起作用）；导出给单元测试核对 */
export const OP_PARAMS = [
  { key: 'method', label: '方法', min: 0, max: OP_METHODS.length - 1, initial: OP_INIT.method, format: (v: number) => OP_METHODS[v] },
  { key: 'k', label: 'κ', min: 0, max: OP_KAPPAS.length - 1, initial: OP_INIT.kappa, format: (v: number) => String(OP_KAPPAS[v]) },
  { key: 'e', label: '学习率 η', min: 0, max: OP_ETAS.length - 1, initial: OP_INIT.eta, format: (v: number) => String(OP_ETAS[v]) },
  { key: 'bc', label: '偏差修正', min: 0, max: 1, initial: OP_INIT.bc, format: (v: number) => OP_BC_NAMES[v] },
];

export default function OptPathExplorer() {
  return (
    <Explorable label="病态二次上的 SGD、动量和 Adam：换方法、拖动 κ 和学习率 η、开关 Adam 的偏差修正，看轨迹、loss 曲线和读数" params={OP_PARAMS}>
      {({ method, k, e, bc }) => (
        <>
          <PathPlot method={method} ki={k} ei={e} bc={bc} />
          <p className="opx__note">
            {`设定：f(x, y) = ½(h_x x² + h_y y²)，陡的 y 方向曲率 h_y = ${OP_H}，平的 x 方向 h_x = ${OP_H}/κ，条件数就是 κ；从 (${OP_X0 < 0 ? '−' : ''}${Math.abs(OP_X0)}, ${OP_Y0}) 出发，用精确的梯度（不加噪声）走 ${OP_STEPS} 步。SGD 是 θ ← θ − η g，要 η < 2/h_y = 0.2 才不发散；动量照 torch 2.12.0、2.15.0 里 SGD 的写法 b ← ${OP_BETA} b + g、θ ← θ − η b，梯度不变时步长趋向 η/(1 − ${OP_BETA}) = 10η；Adam 用同样两个版本的默认 β₁ = 0.9、β₂ = 0.999、ε = 10⁻⁸，「偏差修正」只对 Adam 起作用。左边的三个椭圆是等高线，x 方向的半轴是 y 方向的 √κ 倍。右边的纵轴是对数的，低于 10⁻⁸（包括正好是 0）的画在底边；这些设定下 loss 比没有超过 10 的。这是一个玩具二次，图里的数都由这个设定精确算出，不是在真实模型上测的。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
