import { F8_FS, F8_GRANS, F8_INIT, F8_NAMES, F8X, f8Int, f8Readouts, f8Stats, f8xBarX, f8xLeft, f8xMid, f8xY, type F8Gran } from '../../lib/fp8-scaling';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

/** 图例：每个 key 一对（色块和名字），色块的左端 */
const LEGEND: readonly (readonly [F8Gran, number])[] = [
  ['tensor', 40],
  ['tile', 110],
  ['block', 180],
  ['mx', 260],
];
/** 读数里 scale 的格式：前三种是 FP32，微缩放是 8 位的指数（只能是 2 的幂） */
const KIND: Record<F8Gran, string> = { tensor: 'FP32', tile: 'FP32', block: 'FP32', mx: '8 位，2 的幂' };
/** 纵轴的刻度：1%、10%、100% */
const TICKS: readonly (readonly [number, string])[] = [
  [0.01, '1%'],
  [0.1, '10%'],
  [1, '100%'],
];

/**
 * 横轴是滑块的六档倍数，每档四根条（四种粒度），条高是离群通道以外的值的平均相对误差，纵轴取对数；当前那一档垫着灰底。
 * 联动 key：tensor、tile、block、mx，各是那种粒度的六根条、图例里它的色块和一行读数；最后一行读数没有 key。
 * 条和图例的色块自己接指针，只接它的内部（pointer-events: fill），描边不算，所以接指针的地方就是看得见的那一块；图例的名字、灰底、刻度和轴线不接指针。
 */
export function Fp8ScalePlot({ fi }: { fi: number }) {
  const rd = f8Readouts(fi);
  const all = F8_FS.map((_, i) => f8Stats(i));
  const errs = F8_GRANS.map((g) => `${F8_NAMES[g]} ${rd.by[g].err}`).join('、');
  const zeros = F8_GRANS.map((g) => rd.by[g].zero).join('、');
  return (
    <div className="f8x" data-f={F8_FS[fi]}>
      <Board width={F8X.W} height={F8X.H} label={`离群通道乘上 ${rd.f}\u00a0倍时，平均相对误差是${errs}；变成 0 的依次是 ${zeros}\u00a0个（共 ${rd.n}\u00a0个值）；逐张量的 γ = ${rd.gamma}`}>
        <text className="f8x__title" x={4} y={F8X.TITLE_Y}>
          离群通道以外的值的平均相对误差（纵轴取对数）
        </text>
        <rect className="f8x__cur" x={f8xLeft(fi)} y={F8X.Y0} width={F8X.GW} height={F8X.Y1 - F8X.Y0} />
        {TICKS.map(([r, t]) => (
          <g key={t}>
            <line className={r === 0.01 ? 'f8x__axis' : 'f8x__grid'} x1={F8X.X0} y1={f8xY(r)} x2={f8xLeft(F8_FS.length - 1) + F8X.GW} y2={f8xY(r)} />
            <text className="f8x__tick" x={F8X.X0 - 4} y={f8xY(r) + 3} textAnchor="end">
              {t}
            </text>
          </g>
        ))}
        {LEGEND.map(([g, lx], j) => (
          <g key={g} className={`f8x__set f8x__set--${g}`} data-hl={g}>
            {all.map((st, i) => {
              const y = f8xY(st.by[g].err);
              return <rect key={i} className={`f8x__bar f8x__bar--${g}`} x={f8xBarX(i, j)} y={y} width={F8X.BAR_W} height={Number((F8X.Y1 - y).toFixed(2))} />;
            })}
            <rect className={`f8x__chip f8x__bar--${g}`} x={lx} y={F8X.LEGEND_Y - F8X.CHIP_H} width={F8X.CHIP_W} height={F8X.CHIP_H} />
          </g>
        ))}
        {F8_FS.map((f, i) => (
          <text key={f} className={i === fi ? 'f8x__tick f8x__tick--cur' : 'f8x__tick'} x={f8xMid(i)} y={F8X.TICK_Y} textAnchor="middle">
            {f8Int(f)}
          </text>
        ))}
        <text className="f8x__tick" x={F8X.X0 + (F8_FS.length * F8X.GW) / 2} y={F8X.NAME_Y} textAnchor="middle">
          离群通道乘上的倍数（示意）
        </text>
        <g className="f8x__key">
          {LEGEND.map(([g, lx]) => (
            <text key={g} className={`f8x__name f8x__pair--${g}`} x={lx + F8X.CHIP_W + 4} y={F8X.LEGEND_Y}>
              {F8_NAMES[g]}
            </text>
          ))}
        </g>
      </Board>
      <div className="f8x__read">
        {F8_GRANS.map((g) => {
          const r = rd.by[g];
          return (
            <p key={g} className="f8x__row-read" data-hl={g}>
              {`${F8_NAMES[g]}：${r.scales}\u00a0个 scale（${KIND[g]}），每个值摊 ${r.bits}\u00a0bit；平均相对误差 `}
              <b data-v={g}>{r.err}</b>
              {'，变成 0 的 '}
              <b data-v={`${g}-zero`}>{r.zero}</b>
              {'\u00a0个，占 '}
              <b data-v={`${g}-share`}>{r.share}</b>
            </p>
          );
        })}
        <p className="f8x__row-read">
          {'离群通道以外共 '}
          <b data-v="n">{rd.n}</b>
          {'\u00a0个值；逐张量的 γ = amax/448 = '}
          <b data-v="gamma">{rd.gamma}</b>
          {'，x/γ 的绝对值不超过 2⁻¹⁰（最小的次正规数 2⁻⁹ 的一半）就变成 0'}
        </p>
      </div>
    </div>
  );
}

/** 一个滑块：离群通道乘上的倍数，按档的序号；导出给单元测试核对 */
export const F8_PARAMS = [{ key: 'f', label: '离群通道的倍数', min: 0, max: F8_FS.length - 1, initial: F8_INIT, format: (v: number) => f8Int(F8_FS[v]) }];

export default function Fp8ScaleExplorer() {
  return (
    <Explorable label="FP8 的四种缩放粒度：拖动离群通道的倍数，看离群通道以外的值误差多大、有多少变成 0" params={F8_PARAMS}>
      {({ f }) => (
        <>
          <Fp8ScalePlot fi={f} />
          <p className="f8x__note">
            示意：X 是 256 × 256 的激活（token × 通道），每个值是 mulberry32（种子 1）的四个均匀随机数之和减 2，第 20 个通道（从 0 数）乘上滑块的倍数，再按四种粒度各量化一遍。逐张量是整个 X 一个 scale；1×128 是每个 token 每 128 个通道一个（DeepSeek-V3 2412.19437 v2 §3.3.2 给激活的分组）；128×128 是每 128 个 token × 128 个通道一个（DeepSeek-V3 给权重的分组，这里用在同一个 X 上只为比较）；微缩放 1×32 是每个 token 每 32 个通道一个。前三种的 scale γ = amax/448，位数按 FP32 的 32 位记（图里用 64 位浮点算）；微缩放的 scale 照 2506.08027 v2 附录 A.1 把 amax/448 向上取到 2 的幂，存成 8 位的指数。每个值除以它那一块的 scale，就近舍入到 FP8（4 位指数、3 位尾数，最大 448）的值，再乘回这个 scale。条高是离群通道以外 65,280 个值的相对误差的平均，变成 0 的算 100%，都按这些设定精确算出；离群通道自己的误差不在图里。当前的倍数那一档垫着灰底。图里只有量化，没有矩阵乘和累加。
          </p>
        </>
      )}
    </Explorable>
  );
}
