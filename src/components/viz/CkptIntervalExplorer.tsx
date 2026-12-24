import { CK_DELTAS, CK_INIT, CK_KEYS, CK_M1S, CK_NAMES, CK_NS, CK_RESTART_MEM, CK_RESTARTS, CK_STALL, CKX, CKX_MARK_ORDER, ckInt, ckJobMtbf, ckReadouts, ckxBands, ckxDotCuts, ckxMarks, ckxPoints, ckxTri, ckxX, ckxY, type CkKey, type CkMarks } from '../../lib/ckpt-interval';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

/** 横轴标 0.1 到 1000 分钟，网格线画在中间三个 */
const X_TICKS: readonly (readonly [number, string])[] = [
  [0.1, '0.1'],
  [1, '1'],
  [10, '10'],
  [100, '100'],
  [1000, '1000'],
];
/** 纵轴标 1%、10%、100%，网格线画在前两个 */
const Y_TICKS: readonly (readonly [number, string])[] = [
  [0.01, '1%'],
  [0.1, '10%'],
  [1, '100%'],
];
/** 图例：第一行三条线，第二行三种记号；每一对的左端 */
const KEY_X = { sync: 4, async: 74, mem: 144, best: 4, young: 92, wall: 204 } as const;

/**
 * 三种保存方式各一条损失随 checkpoint 间隔变化的线（两边都是对数轴），线上标出最低点（圆）和 Young 的 τ*（尖朝下的三角，尖落在线上）。
 * 联动 key：sync、async、mem 各是一条线（热区是剪开的带子）、线上的两个记号和一行读数；记号另成一组画在三块热区后面，免得被后画的热区盖住。
 * 记号按 CKX_MARK_ORDER 从下面那条线画起，两个圆叠在一起时各画中垂线自己那一边（ckxDotCuts），每个圆心都指得到它自己那一组。
 * 异步保存要 τ ≥ w（w 取滑块上的保存时间 δ，图例写的是 τ ≥ δ）：τ = w 处的竖虚线不在任何一组里、不接指针，点亮的不是异步保存时和它的图例一起变淡。
 * 图例没有 key：每一对讲它那一组，点亮别的组时变淡；最低点和 Young 的三角的图例讲每一条线，不变淡。
 */
export function CkptPlot({ ni, mi, di, ri }: { ni: number; mi: number; di: number; ri: number }) {
  const rd = ckReadouts(ni, mi, di, ri);
  const n = CK_NS[ni];
  const m1 = CK_M1S[mi];
  const delta = CK_DELTAS[di];
  const restart = CK_RESTARTS[ri];
  const mtbf = ckJobMtbf(60 * m1, n);
  const bands = ckxBands(mtbf, delta, restart);
  const marks = Object.fromEntries(CK_KEYS.map((k) => [k, ckxMarks(k, mtbf, delta, restart)])) as Record<CkKey, CkMarks>;
  const cuts = ckxDotCuts({ sync: marks.sync.best, async: marks.async.best, mem: marks.mem.best });
  const bound = rd.bound === 'true';
  const bottom = CKX.Y0 + CKX.PH;
  const right = CKX.X0 + CKX.PW;
  return (
    <div className="ckx" data-n={n} data-m1={m1} data-delta={delta} data-restart={restart} data-bound={rd.bound}>
      <Board
        width={CKX.W}
        height={CKX.H}
        label={`${rd.n}\u00a0张卡、每张卡平均 ${rd.m1}\u00a0小时出一次故障，整个任务平均 ${rd.mtbf} 出一次；保存 ${rd.d}\u00a0分钟、从存储重启 ${rd.r}\u00a0分钟时，同步保存的最低点在 ${rd.syncBest}，损失 ${rd.syncLost}；异步保存${bound ? '被写一次的时间顶在' : '的最低点在'} ${rd.asyncBest}，损失 ${rd.asyncLost}；内存副本的最低点在 ${rd.memBest}，损失 ${rd.memLost}`}
      >
        <text className="ckx__title" x={4} y={CKX.TITLE_Y}>
          {`整个任务平均 ${rd.mtbf} 出一次故障：丢掉的墙钟时间（对数刻度）`}
        </text>
        <rect className="ckx__frame" x={CKX.X0} y={CKX.Y0} width={CKX.PW} height={CKX.PH} />
        {Y_TICKS.slice(0, -1).map(([v]) => (
          <line key={`g${v}`} className="ckx__grid" x1={CKX.X0} y1={ckxY(v)} x2={right} y2={ckxY(v)} />
        ))}
        {X_TICKS.slice(1, -1).map(([t]) => (
          <line key={`v${t}`} className="ckx__grid" x1={ckxX(t)} y1={CKX.Y0} x2={ckxX(t)} y2={bottom} />
        ))}
        {Y_TICKS.map(([v, s]) => (
          <text key={`y${v}`} className="ckx__tick" x={CKX.X0 - 3} y={ckxY(v) + 3} textAnchor="end">
            {s}
          </text>
        ))}
        {X_TICKS.map(([t, s]) => (
          <text key={`x${t}`} className="ckx__tick" x={ckxX(t)} y={CKX.TICK_Y} textAnchor="middle">
            {s}
          </text>
        ))}
        <text className="ckx__tick" x={CKX.X0 + CKX.PW / 2} y={CKX.NAME_Y} textAnchor="middle">
          checkpoint 间隔 τ（分钟，对数刻度）
        </text>
        <line className="ckx__wall ckx__wall--plot" x1={ckxX(delta)} y1={CKX.Y0} x2={ckxX(delta)} y2={bottom} />
        {CK_KEYS.map((k) => (
          <g key={k} className={`ckx__set ckx__set--${k}`} data-hl={k}>
            <polygon className="ckx__hitband" points={bands[k]} />
            <polyline className={`ckx__curve ckx__curve--${k}`} points={ckxPoints(k, mtbf, delta, restart)} />
          </g>
        ))}
        {CKX_MARK_ORDER.map((k) => {
          const mk = marks[k];
          const cut = cuts[k];
          return (
            <g key={k} className={`ckx__mk ckx__mk--${k}`} data-hl={k}>
              {mk.young && <polygon className={`ckx__tri ckx__fill--${k}`} points={ckxTri(mk.young.x, mk.young.y)} />}
              {cut ? <path className={`ckx__dot ckx__fill--${k}`} d={cut} /> : <circle className={`ckx__dot ckx__fill--${k}`} cx={mk.best.x} cy={mk.best.y} r={CKX.DOT_R} />}
            </g>
          );
        })}
        <g className="ckx__key">
          {CK_KEYS.map((k) => (
            <g key={k} className={`ckx__pair ckx__pair--${k}`}>
              <line className={`ckx__swatch ckx__curve ckx__curve--${k}`} x1={KEY_X[k]} y1={CKX.LEGEND_Y - 3} x2={KEY_X[k] + CKX.SWATCH_W} y2={CKX.LEGEND_Y - 3} />
              <text className="ckx__name" x={KEY_X[k] + 16} y={CKX.LEGEND_Y}>
                {CK_NAMES[k]}
              </text>
            </g>
          ))}
          <g className="ckx__pair ckx__pair--best">
            <circle className="ckx__swatch ckx__dot ckx__fill--plain" cx={KEY_X.best + 6} cy={CKX.LEGEND_Y2 - 3} r={CKX.DOT_R} />
            <text className="ckx__name" x={KEY_X.best + 16} y={CKX.LEGEND_Y2}>
              曲线的最低点
            </text>
          </g>
          <g className="ckx__pair ckx__pair--young">
            <polygon className="ckx__swatch ckx__tri ckx__fill--plain" points={ckxTri(KEY_X.young + 6, CKX.LEGEND_Y2)} />
            <text className="ckx__name" x={KEY_X.young + 16} y={CKX.LEGEND_Y2}>
              Young 的一阶估计
            </text>
          </g>
          <g className="ckx__pair ckx__pair--wall">
            <line className="ckx__swatch ckx__wall" x1={KEY_X.wall + 6} y1={CKX.LEGEND_Y2 - 8} x2={KEY_X.wall + 6} y2={CKX.LEGEND_Y2 + 1} />
            <text className="ckx__name" x={KEY_X.wall + 16} y={CKX.LEGEND_Y2}>
              异步保存要 τ ≥ δ
            </text>
          </g>
        </g>
      </Board>
      <div className="ckx__read">
        <p className="ckx__row-read">
          {`${rd.n}\u00a0张卡、每张卡平均 ${rd.m1}\u00a0小时出一次故障：整个任务平均 `}
          <b data-v="mtbf">{rd.mtbf}</b>
          {' 出一次'}
        </p>
        <p className="ckx__row-read" data-hl="sync">
          {`同步保存（每次停 ${rd.d}\u00a0分钟，从存储重启 ${rd.r}\u00a0分钟）：Young 的 τ* `}
          <b data-v="syncYoung">{rd.syncYoung}</b>
          {'，一阶估的损失 '}
          <b data-v="syncFirst">{rd.syncFirst}</b>
          {'；曲线的最低点 '}
          <b data-v="syncBest">{rd.syncBest}</b>
          {'，损失 '}
          <b data-v="syncLost">{rd.syncLost}</b>
        </p>
        <p className="ckx__row-read" data-hl="async">
          {`异步保存（每次停 ${CK_STALL}\u00a0分钟，后台写 ${rd.d}\u00a0分钟，从存储重启 ${rd.r}\u00a0分钟）：Young 的 τ* `}
          <b data-v="asyncYoung">{rd.asyncYoung}</b>
          {'，一阶估的损失 '}
          <b data-v="asyncFirst">{rd.asyncFirst}</b>
          {bound ? '；τ 不能比写一次短，最低点顶在 ' : '；曲线的最低点 '}
          <b data-v="asyncBest">{rd.asyncBest}</b>
          {'，损失 '}
          <b data-v="asyncLost">{rd.asyncLost}</b>
        </p>
        <p className="ckx__row-read" data-hl="mem">
          {`内存副本（每次停 ${CK_STALL}\u00a0分钟，从别的节点的内存恢复 ${CK_RESTART_MEM}\u00a0分钟）：Young 的 τ* `}
          <b data-v="memYoung">{rd.memYoung}</b>
          {'，一阶估的损失 '}
          <b data-v="memFirst">{rd.memFirst}</b>
          {'；曲线的最低点 '}
          <b data-v="memBest">{rd.memBest}</b>
          {'，损失 '}
          <b data-v="memLost">{rd.memLost}</b>
        </p>
      </div>
    </div>
  );
}

/** 四个滑块：卡数、单卡的平均无故障时间、保存时间、从存储重启的时间，都按档的序号；导出给单元测试核对 */
export const CK_PARAMS = [
  { key: 'n', label: '卡数 N', min: 0, max: CK_NS.length - 1, initial: CK_INIT.n, format: (v: number) => ckInt(CK_NS[v]) },
  { key: 'm1', label: '单卡故障间隔 M₁', min: 0, max: CK_M1S.length - 1, initial: CK_INIT.m1, format: (v: number) => `${ckInt(CK_M1S[v])}\u00a0小时` },
  { key: 'd', label: '保存时间 δ', min: 0, max: CK_DELTAS.length - 1, initial: CK_INIT.d, format: (v: number) => `${CK_DELTAS[v]}\u00a0分钟` },
  { key: 'r', label: '重启时间 R', min: 0, max: CK_RESTARTS.length - 1, initial: CK_INIT.r, format: (v: number) => `${CK_RESTARTS[v]}\u00a0分钟` },
];

export default function CkptIntervalExplorer() {
  return (
    <Explorable label="checkpoint 间隔和损失：拖动卡数、单卡的故障间隔、保存时间和重启时间，看三种保存方式的损失和各自的最低点怎样变" params={CK_PARAMS}>
      {({ n, m1, d, r }) => (
        <>
          <CkptPlot ni={n} mi={m1} di={d} ri={r} />
          <p className="ckx__note">
            示意：卡数、故障间隔和三种保存方式的时间都是随手取的，不是哪一套系统的实测。每张卡的故障彼此独立、都按指数分布，平均 M₁ 出一次，所以整个任务平均 M = M₁/N 出一次。每算 τ 存一次 checkpoint，存的时候训练停下；出故障时丢掉上次存好以后算的，再花 R 重启，存和重启的时候也可能再出故障。曲线按 1302.3752 v2 §3 给的指数分布下的精确式画（不计等机器修好的时间时，就是它引的 Daly 2006 的式 (20)），纵轴是墙钟时间里没在做有用计算的比例。同步保存每次停 δ；异步保存只停拷到主机内存的 0.1 分钟，后台写 w（取滑块上的保存时间 δ），下一次保存要等上一次写完，所以 τ ≥ w（竖虚线），写的时候出故障、这一份还没写完的损失不计；内存副本也只停 0.1 分钟，从别的节点内存里的副本恢复，重启 1 分钟。三角是 Young 的一阶估计 τ* = √(2 × 停顿 × M) 落在线上的位置，一阶估的损失是 停顿/τ + τ/(2M) + R/M（内存副本的 R 是 1 分钟），M 只有几十分钟时可以超过 100%；异步保存的 τ* 比写一次还短时不画三角。两条线挨得很近时（比如 1,000 张卡、重启 5 分钟），上面那条线的记号盖在下面那条线的三角上，两个圆叠在一起时各画自己那一边。读数按这个模型算出，取三位有效数字。
          </p>
        </>
      )}
    </Explorable>
  );
}
