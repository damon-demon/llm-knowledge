import { CL_ALGOS, CL_CAPS, CL_DDP_N, CL_INIT, CL_NS, CLX, clCross, clCurve, clReadouts, clTime, clTimeline, clxBands, clxT, clxX, clxY, type ClAlgo } from '../../lib/collectives';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

/** 左边横轴标 1 KiB、1 MiB、1 GiB（第一个从刻度往右写，最后一个往左写，都不出框） */
const X_TICKS: readonly (readonly [number, string])[] = [
  [2 ** -10, '1 KiB'],
  [1, '1 MiB'],
  [2 ** 10, '1 GiB'],
];
/** 左边纵轴标 10 µs 到 1 s 的六个 10 的幂（三位数的写成 0.1 ms、0.1 s，免得出框），网格线画在中间四个 */
const Y_TICKS: readonly (readonly [number, string])[] = [
  [10, '10 µs'],
  [100, '0.1 ms'],
  [1e3, '1 ms'],
  [1e4, '10 ms'],
  [1e5, '0.1 s'],
  [1e6, '1 s'],
];
/** 右边横轴标 0、2、4、6 ms */
const T_TICKS: readonly number[] = [0, 2000, 4000, 6000];
const NAMES: Record<ClAlgo, string> = { ring: 'ring', rd: 'recursive doubling', hier: '分层' };
/** 图例：第一行讲左边，第二行讲右边；每一对的左端 */
const KEY_X = { ring: 4, rd: 48, hier: 170, cross: 220, bwd: 4, comm: 54, exposed: 104, end: 214 } as const;
const pts = (algo: ClAlgo, n: number) =>
  clCurve(algo, n)
    .map(([m, t]) => `${clxX(m)},${clxY(t)}`)
    .join(' ');

/**
 * 左边是 n 张卡上三种 all-reduce 的时间随消息大小的变化（两边都是对数轴），右边是 64 卡上 DDP 的梯度按桶 all-reduce、和反向重叠的时间线。
 * 联动 key：ring、rd、hier 各是一条曲线（热区是剪开的带子）和一行读数；cross 是 recursive doubling 和分层的交点（一个圈）和一行读数；
 * bwd 是反向那一行的各段，comm 是通信那一行的各段，exposed 是反向结束以后还在通信的那一截，各有一行读数。
 * 反向结束的竖线不在任何一组里。图例没有 key：每一对讲它那一组，点亮别的组时变淡；「反向结束」点亮哪一组都变淡。
 * cross 最后画：交点上三块热区的宽都是 0，指针落在圈上。
 */
export function CollectivesPlot({ ni, ci }: { ni: number; ci: number }) {
  const rd = clReadouts(ni, ci);
  const n = CL_NS[ni];
  const cap = CL_CAPS[ci];
  const tl = clTimeline(cap);
  const bands = clxBands(n);
  const cross = clCross(n);
  const bottom = CLX.PY + CLX.PH;
  let prev = 0;
  const segs = tl.buckets.map((b, i) => {
    const x0 = clxT(prev);
    prev = b.ready;
    return { x0, x1: clxT(b.ready), tone: i % 2 === 0 ? 'a' : 'b' };
  });
  return (
    <div className="clx" data-n={n} data-cap={cap}>
      <Board
        width={CLX.W}
        height={CLX.H}
        label={`${n}\u00a0张卡：消息小于 ${rd.cross} 时 recursive doubling 最快，再大分层最快；64\u00a0张卡、桶的上限 ${cap}\u00a0MiB 时 ${rd.buckets}\u00a0个桶，通信合计 ${rd.comm}，反向结束以后还要等 ${rd.exposed}`}
      >
        <text className="clx__title" x={CLX.LX} y={CLX.PY - 6}>
          {`${n} 卡 all-reduce 的时间`}
        </text>
        <text className="clx__title" x={CLX.RX} y={CLX.PY - 6}>
          {`${CL_DDP_N} 卡上的 DDP：反向和通信`}
        </text>
        <rect className="clx__frame" x={CLX.LX} y={CLX.PY} width={CLX.LW} height={CLX.PH} />
        {Y_TICKS.slice(1, -1).map(([t]) => (
          <line key={`g${t}`} className="clx__grid" x1={CLX.LX} y1={clxY(t)} x2={CLX.LX + CLX.LW} y2={clxY(t)} />
        ))}
        <rect className="clx__frame" x={CLX.RX} y={CLX.PY} width={CLX.RW} height={CLX.PH} />
        {Y_TICKS.map(([t, s]) => (
          <text key={`y${t}`} className="clx__ytick" x={CLX.LX - 3} y={clxY(t) + 3} textAnchor="end">
            {s}
          </text>
        ))}
        {X_TICKS.map(([m, s], i) => (
          <text key={`x${s}`} className="clx__tick" x={clxX(m)} y={CLX.TICK_Y} textAnchor={i === 0 ? 'start' : i === X_TICKS.length - 1 ? 'end' : 'middle'}>
            {s}
          </text>
        ))}
        {T_TICKS.map((t, i) => (
          <text key={`t${t}`} className="clx__tick" x={clxT(t)} y={CLX.TICK_Y} textAnchor={i === 0 ? 'start' : 'middle'}>
            {`${t / 1000} ms`}
          </text>
        ))}
        <text className="clx__tick" x={CLX.LX + CLX.LW / 2} y={CLX.NAME_Y} textAnchor="middle">
          每张卡的消息（对数刻度）
        </text>
        <text className="clx__tick" x={CLX.RX + CLX.RW / 2} y={CLX.NAME_Y} textAnchor="middle">
          时间
        </text>
        <text className="clx__ytick" x={CLX.RX - 3} y={CLX.BWD_Y + CLX.BAR_H / 2 + 3} textAnchor="end">
          反向
        </text>
        <text className="clx__ytick" x={CLX.RX - 3} y={CLX.COMM_Y + CLX.BAR_H / 2 + 3} textAnchor="end">
          通信
        </text>
        <line className="clx__end" x1={clxT(tl.bwd)} y1={CLX.PY} x2={clxT(tl.bwd)} y2={bottom} />
        {CL_ALGOS.map((a) => (
          <g key={a} className={`clx__set clx__set--${a}`} data-hl={a}>
            <polygon className="clx__hitband" points={bands[a]} />
            <polyline className={`clx__curve clx__curve--${a}`} points={pts(a, n)} />
          </g>
        ))}
        <g className="clx__set clx__set--bwd" data-hl="bwd">
          {segs.map((s, i) => (
            <rect key={i} className={`clx__seg clx__seg--bwd clx__seg--${s.tone}`} x={s.x0} y={CLX.BWD_Y} width={Number((s.x1 - s.x0).toFixed(2))} height={CLX.BAR_H} />
          ))}
        </g>
        <g className="clx__set clx__set--comm" data-hl="comm">
          {tl.buckets.map((b, i) => (
            <rect key={i} className={`clx__seg clx__seg--comm clx__seg--${i % 2 === 0 ? 'a' : 'b'}`} x={clxT(b.start)} y={CLX.COMM_Y} width={Number((clxT(b.end) - clxT(b.start)).toFixed(2))} height={CLX.BAR_H} />
          ))}
        </g>
        <g className="clx__set clx__set--exposed" data-hl="exposed">
          <rect className="clx__exposed" x={clxT(tl.bwd)} y={CLX.EXP_Y} width={Number((clxT(tl.end) - clxT(tl.bwd)).toFixed(2))} height={6} />
        </g>
        <g className="clx__set clx__set--cross" data-hl="cross">
          <circle className="clx__hitring" cx={clxX(cross)} cy={clxY(clTime('rd', n, cross))} r={7} />
          <circle className="clx__ring" cx={clxX(cross)} cy={clxY(clTime('rd', n, cross))} r={4} />
        </g>
        <g className="clx__key">
          {CL_ALGOS.map((a) => (
            <g key={a} className={`clx__pair clx__pair--${a}`}>
              <line className={`clx__swatch clx__curve clx__curve--${a}`} x1={KEY_X[a]} y1={CLX.LEGEND_Y - 3} x2={KEY_X[a] + 12} y2={CLX.LEGEND_Y - 3} />
              <text className="clx__name" x={KEY_X[a] + 16} y={CLX.LEGEND_Y}>
                {NAMES[a]}
              </text>
            </g>
          ))}
          <g className="clx__pair clx__pair--cross">
            <circle className="clx__swatch clx__ring" cx={KEY_X.cross + 6} cy={CLX.LEGEND_Y - 3} r={3} />
            <text className="clx__name" x={KEY_X.cross + 16} y={CLX.LEGEND_Y}>
              交点
            </text>
          </g>
          {(['bwd', 'comm'] as const).map((k) => (
            <g key={k} className={`clx__pair clx__pair--${k}`}>
              <rect className={`clx__swatch clx__seg clx__seg--${k} clx__seg--a`} x={KEY_X[k]} y={CLX.LEGEND_Y2 - 8} width={12} height={8} />
              <text className="clx__name" x={KEY_X[k] + 16} y={CLX.LEGEND_Y2}>
                {k === 'bwd' ? '反向' : '通信'}
              </text>
            </g>
          ))}
          <g className="clx__pair clx__pair--exposed">
            <rect className="clx__swatch clx__exposed" x={KEY_X.exposed} y={CLX.LEGEND_Y2 - 6} width={12} height={5} />
            <text className="clx__name" x={KEY_X.exposed + 16} y={CLX.LEGEND_Y2}>
              反向结束后的通信
            </text>
          </g>
          <g className="clx__pair clx__pair--end">
            <line className="clx__swatch clx__end" x1={KEY_X.end + 6} y1={CLX.LEGEND_Y2 - 8} x2={KEY_X.end + 6} y2={CLX.LEGEND_Y2 + 1} />
            <text className="clx__name" x={KEY_X.end + 16} y={CLX.LEGEND_Y2}>
              反向结束
            </text>
          </g>
        </g>
      </Board>
      <div className="clx__read">
        <p className="clx__row-read" data-hl="ring">
          {'ring：1\u00a0KiB 时 '}
          <b data-v="ringS">{rd.ringS}</b>
          {'，1\u00a0GiB 时 '}
          <b data-v="ringB">{rd.ringB}</b>
        </p>
        <p className="clx__row-read" data-hl="rd">
          {'recursive doubling：'}
          <b data-v="rdS">{rd.rdS}</b>
          {'、'}
          <b data-v="rdB">{rd.rdB}</b>
        </p>
        <p className="clx__row-read" data-hl="hier">
          {'分层：'}
          <b data-v="hierS">{rd.hierS}</b>
          {'、'}
          <b data-v="hierB">{rd.hierB}</b>
        </p>
        <p className="clx__row-read" data-hl="cross">
          {'消息小于 '}
          <b data-v="cross">{rd.cross}</b>
          {' 时 recursive doubling 最快，再大分层最快'}
        </p>
        <p className="clx__row-read" data-hl="bwd">
          {'反向 '}
          <b data-v="bwd">{rd.bwd}</b>
          {'，梯度装进 '}
          <b data-v="buckets">{rd.buckets}</b>
          {'\u00a0个桶：'}
          <b data-v="sizes">{rd.sizes}</b>
          {'\u00a0MiB'}
        </p>
        <p className="clx__row-read" data-hl="comm">
          {'通信合计 '}
          <b data-v="comm">{rd.comm}</b>
          {'（这些桶在 64\u00a0卡上都是分层最快）'}
        </p>
        <p className="clx__row-read" data-hl="exposed">
          {'反向结束以后还要等 '}
          <b data-v="exposed">{rd.exposed}</b>
        </p>
      </div>
    </div>
  );
}

/** 两个滑块：卡数和桶的上限，都按档的序号；导出给单元测试核对 */
export const CL_PARAMS = [
  { key: 'n', label: '卡数 N', min: 0, max: CL_NS.length - 1, initial: CL_INIT.n, format: (v: number) => String(CL_NS[v]) },
  { key: 'cap', label: '桶的上限', min: 0, max: CL_CAPS.length - 1, initial: CL_INIT.cap, format: (v: number) => `${CL_CAPS[v]}\u00a0MiB` },
];

export default function CollectivesExplorer() {
  return (
    <Explorable label="all-reduce 的算法和 DDP 的桶：拖动卡数看三种算法的时间怎样变，拖动桶的上限看通信怎样和反向重叠" params={CL_PARAMS}>
      {({ n, cap }) => (
        <>
          <CollectivesPlot ni={n} ci={cap} />
          <p className="clx__note">
            示意：两级的 α-β 模型，常数是随手取的，不是哪一种硬件的实测。每个节点 8 张卡，每张卡有自己的一条跨节点链路；一条消息在节点内要 2 µs 加上每 MiB 5 µs，跨节点要 20 µs 加上每 MiB 30 µs。ring 是一个串起所有卡的环，每一步都要等跨节点的那一跳；recursive doubling 先在节点内走 3 步、再跨节点走 log₂(N/8) 步，每步交换整条消息；分层先在节点内 reduce-scatter，再让 8 个跨节点的环各 all-reduce 自己那 1/8，最后在节点内 all-gather。右边固定 64 张卡：一个玩具模型的 12 个梯度张量（每层 MLP 16 MiB、attention 8 MiB，共 6 层）按反向里就绪的顺序装桶，整个张量放进去，装到不小于上限就关上，所有桶用同一个上限；反向每 MiB 梯度 30 µs，一个桶的梯度算完就开始 all-reduce，用 64 卡上最快的那种，通信排成一队。读数按这个模型精确算出，取三位有效数字。
          </p>
        </>
      )}
    </Explorable>
  );
}
