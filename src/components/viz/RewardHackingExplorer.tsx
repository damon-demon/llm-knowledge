import { bonN, curvePath, gold, peak, RH, RH_BETA, RH_NAME, RH_PROXY, RH_SIZES, rhFmt, rhX, rhY, zero, type Method } from '../../lib/reward-hacking';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const X_TICKS = [0, 1, 2, 3, 4, 5];
const Y_TICKS = [0, 1, 2, 3, 4];

interface Props {
  method: Method;
  /** proxy RM 大小的档位，0 到 4 */
  size: number;
}

/**
 * 横轴是 √KL，纵轴是相对初始 policy 的 RM 分数。虚线是 proxy RM 的分数（优化的目标），主色实线是金标准 RM 的分数；
 * 圆点和竖的点线标出金标准分数的峰值，峰值右边的底色是过度优化的区间。
 * 联动 key：gold（金标准曲线和它的形式）、peak（峰值标记和读数）、kl（BoN 的 n 的读数）↔ reward_hacking.py 里对应的行；
 * proxy（proxy 线和峰值处的读数）没有对应的代码行，只在图里互相联动。
 */
export function HackingCurves({ method, size }: Props) {
  const beta = RH_BETA[method][size];
  const pk = peak(method, beta);
  const z = zero(method, beta);
  const proxyAtPeak = RH_PROXY * pk.d;
  const form = method === 'bon' ? `d(1 − ${beta.toFixed(2)}·d)` : `d(1 − ${beta.toFixed(2)}·log d)`;
  const dProxyTop = RH.YMAX / RH_PROXY;
  return (
    <div className="rhk" data-method={method} data-size={size}>
      <Board width={RH.W} height={RH.H} label={`${RH_NAME[method]}，proxy RM ${RH_SIZES[size]}：金标准分数 ${form}，在 √KL = ${rhFmt(pk.d)} 处最高，为 ${rhFmt(pk.gold)}`}>
        <rect className="rhk__over" x={rhX(pk.d)} y={RH.Y1} width={RH.X1 - rhX(pk.d)} height={RH.Y0 - RH.Y1} />
        <text className="rhk__overlabel" x={RH.X1 - 4} y={RH.Y1 + 12} textAnchor="end">
          过度优化
        </text>
        {Y_TICKS.map((t) => (
          <g key={`y${t}`}>
            <line className={t === 0 ? 'rhk__zero' : 'rhk__grid'} x1={RH.X0} y1={rhY(t)} x2={RH.X1} y2={rhY(t)} />
            <text className="rhk__tick" x={RH.X0 - 4} y={rhY(t) + 3} textAnchor="end">
              {t}
            </text>
          </g>
        ))}
        {X_TICKS.map((d) => (
          <text key={`x${d}`} className="rhk__tick" x={rhX(d)} y={RH.Y0 + 12} textAnchor="middle">
            {d}
          </text>
        ))}
        <line className="rhk__axis" x1={RH.X0} y1={RH.Y0} x2={RH.X1} y2={RH.Y0} />
        <line className="rhk__axis" x1={RH.X0} y1={RH.Y0} x2={RH.X0} y2={RH.Y1} />
        <text className="rhk__tick" x={RH.X1} y={RH.Y0 + 26} textAnchor="end">
          √KL（离初始 policy 多远）
        </text>
        <line className="rhk__proxy" data-hl="proxy" x1={rhX(0)} y1={rhY(0)} x2={rhX(dProxyTop)} y2={rhY(RH.YMAX)} />
        <text className="rhk__name" x={rhX(dProxyTop) - 6} y={RH.Y1 + 10} textAnchor="end">
          proxy
        </text>
        <path className="rhk__gold" data-hl="gold" d={curvePath((d) => gold(method, d, beta))} />
        <g className="rhk__peak" data-hl="peak">
          <line className="rhk__peakline" x1={rhX(pk.d)} y1={RH.Y0} x2={rhX(pk.d)} y2={rhY(pk.gold)} />
          <circle className="rhk__dot" cx={rhX(pk.d)} cy={rhY(pk.gold)} r={3.5} />
        </g>
        <text className="rhk__name rhk__name--gold" x={rhX(pk.d)} y={rhY(pk.gold) - 8} textAnchor="middle">
          金标准
        </text>
      </Board>
      <div className="rhk__read mono">
        <p className="rhk__row" data-rhk="gold" data-hl="gold">
          {`${RH_NAME[method]} 的金标准分数：`}
          <b data-v="form">{form}</b>
        </p>
        <p className="rhk__row" data-rhk="peak" data-hl="peak">
          {'峰值：√KL = '}
          <b data-v="peak-d">{rhFmt(pk.d)}</b>
          {'（KL = '}
          <b data-v="peak-kl">{rhFmt(pk.d * pk.d)}</b>
          {'）时最高，为 '}
          <b data-v="peak-gold">{rhFmt(pk.gold)}</b>
        </p>
        <p className="rhk__row" data-rhk="proxy" data-hl="proxy">
          {'此时 proxy 分数 '}
          <b data-v="proxy">{rhFmt(proxyAtPeak)}</b>
          {'，比金标准高 '}
          <b data-v="gap">{rhFmt(proxyAtPeak - pk.gold)}</b>
        </p>
        <p data-rhk="zero">
          {'√KL 超过 '}
          <b data-v="zero">{rhFmt(z)}</b>
          {z > RH.DMAX ? '（在横轴之外）以后，金标准分数比优化前还低' : ' 以后，金标准分数比优化前还低'}
        </p>
        {method === 'bon' ? (
          <p className="rhk__row" data-rhk="kl" data-hl="kl">
            {'BoN 要到峰值的 KL，至少要 n = '}
            <b data-v="n">{String(Math.ceil(bonN(pk.d * pk.d)))}</b>
          </p>
        ) : (
          <p data-rhk="kl">RL 的 KL 没有这样的闭式解：不加 KL 惩罚时，它随训练步数大约平方增长</p>
        )}
      </div>
    </div>
  );
}

/** 切换 BoN 和 RL、拖动 proxy RM 的大小，看金标准分数先升后降（reward-hacking 页「图示」） */
export default function RewardHackingExplorer() {
  return (
    <Explorable
      label="过度优化：切换 BoN 和 RL，拖动 proxy RM 的大小，看 proxy 分数一直涨、金标准分数先升后降"
      params={[
        { key: 'm', label: '优化方法', min: 0, max: 1, initial: 0, format: (v) => (v === 0 ? 'BoN' : 'RL') },
        { key: 's', label: 'proxy RM 大小', min: 0, max: 4, initial: 2, format: (v) => RH_SIZES[v] },
      ]}
    >
      {({ m, s }) => (
        <>
          <HackingCurves method={m === 0 ? 'bon' : 'rl'} size={s} />
          <p className="rhk__note">
            函数形式来自 Gao 等（2210.10760）：BoN 是 d(α − βd)，RL 是 d(α − β log d)，d = √KL，log 取自然对数。系数是本页选的示意值，不是论文拟合的：α 固定为 1（原文里 BoN 的 α 也随 RM 大小变，RL 的 α 几乎不变），β 随 proxy RM 变大而变小，proxy 画成斜率 1.2 的直线。两种方法共用一条横轴只为方便切换，图里 RL 的曲线处处高于 BoN 是示意系数造成的：原文按 KL 算，RL 的优化和过度优化都比 BoN 慢，RL 消耗的 KL 多得多。RL 的形式在原点附近大概不成立（斜率无穷大），所以原点附近 RL 的金标准线会画到 proxy 线上面。
          </p>
        </>
      )}
    </Explorable>
  );
}
