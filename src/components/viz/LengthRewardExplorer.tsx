import { clipBelow, dapoPoints, kimiPoints, l1Points, LR, LR_INIT, LR_UNIT, LR_X_MAX, lrPath, lrX, lrY } from '../../lib/length-rewards';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const X_TICKS = [0, 4096, 8192, 12288, 16384, 20480, 24576];
const Y_TICKS = [1, 0, -1];
const TITLES = ['Kimi k1.5：组内长度奖励', 'L1：目标长度惩罚（加上答对的 1 分）', 'DAPO：软超长惩罚（不看对错）'];
const tok = (v: number): string => String(Math.round(v));

interface Props {
  /** 都以 token 计；alpha 是 L1 的系数本身 */
  lo: number;
  hi: number;
  target: number;
  alpha: number;
  lmax: number;
  lcache: number;
}

/**
 * 横轴是回答长度，三块从上到下是 Kimi k1.5、L1、DAPO 的长度奖励，纵轴都是 −1 到 1。实线是答对，虚线是答错；细竖线标出组内最短和最长、目标长度、DAPO 开始扣分和扣满的位置。
 * 联动 key：kimi（Kimi 的两条线、它的读数 ↔ overthinking.py 里按对错选 λ 的一行）；l1（L1 的两条线、读数 ↔ l1_exact_reward 的 return）；
 * dapo（DAPO 的线、读数 ↔ dapo_length_reward 的 return）。每条细线都在同一个 g 里先画一条透明的宽命中线。
 */
export function LengthRewardPlots({ lo, hi, target, alpha, lmax, lcache }: Props) {
  const same = hi === lo;
  const kimiOk = kimiPoints(lo, hi, true);
  const kimiBad = kimiPoints(lo, hi, false);
  const l1Ok = lrPath(1, clipBelow(l1Points(target, alpha, true)));
  const l1Bad = lrPath(1, clipBelow(l1Points(target, alpha, false)));
  const dapo = lrPath(2, [dapoPoints(lmax, lcache)]);
  const marks: [number, number][] = [[0, lo], [0, hi], [1, target], [2, lmax - lcache], [2, lmax]];
  return (
    <div className="lrx">
      <Board
        width={LR.W}
        height={LR.H}
        label={`三种长度奖励：Kimi 组内 ${tok(lo)} 到 ${tok(hi)} 个 token，L1 目标 ${tok(target)}、α = ${alpha.toFixed(4)}，DAPO 从 ${tok(lmax - lcache)} 开始扣、${tok(lmax)} 扣到 −1`}
      >
        {TITLES.map((t, p) => (
          <g key={t}>
            <text className="lrx__title" x={LR.X0} y={p * LR.PANEL_H + 10}>
              {t}
            </text>
            {Y_TICKS.map((v) => (
              <g key={v}>
                <line className={v === 0 ? 'lrx__zero' : 'lrx__grid'} x1={LR.X0} y1={lrY(p, v)} x2={LR.X1} y2={lrY(p, v)} />
                <text className="lrx__tick" x={LR.X0 - 4} y={lrY(p, v) + 3} textAnchor="end">
                  {v === -1 ? '−1' : String(v)}
                </text>
              </g>
            ))}
          </g>
        ))}
        {marks.map(([p, x], i) => (
          <line key={i} className="lrx__mark" x1={lrX(x)} y1={lrY(p, 1)} x2={lrX(x)} y2={lrY(p, -1)} />
        ))}
        {X_TICKS.map((t) => (
          <text key={t} className="lrx__tick" x={lrX(t)} y={LR.TICK_Y} textAnchor="middle">
            {t === 0 ? '0' : `${t / 1024}k`}
          </text>
        ))}
        <text className="lrx__tick" x={LR.X1} y={LR.CAPTION_Y} textAnchor="end">
          回答长度（token）
        </text>
        <g className="lrx__kimi" data-hl="kimi">
          {same ? (
            <circle className="lrx__dot" cx={lrX(lo)} cy={lrY(0, 0)} r={3.5} />
          ) : (
            <>
              <path className="lrx__hit" d={lrPath(0, [kimiOk])} />
              <path className="lrx__hit" d={lrPath(0, [kimiBad])} />
              <path className="lrx__curve lrx__curve--ok" d={lrPath(0, [kimiOk])} />
              <path className="lrx__curve lrx__curve--bad" d={lrPath(0, [kimiBad])} />
            </>
          )}
        </g>
        <g className="lrx__l1" data-hl="l1">
          <path className="lrx__hit" d={l1Ok} />
          <path className="lrx__hit" d={l1Bad} />
          <path className="lrx__curve lrx__curve--ok" d={l1Ok} />
          <path className="lrx__curve lrx__curve--bad" d={l1Bad} />
        </g>
        <g className="lrx__dapo" data-hl="dapo">
          <path className="lrx__hit" d={dapo} />
          <path className="lrx__curve lrx__curve--ok" d={dapo} />
        </g>
        <g className="lrx__legend">
          <line className="lrx__key lrx__key--ok" x1={LR.X0} y1={LR.LEGEND_Y} x2={LR.X0 + 18} y2={LR.LEGEND_Y} />
          <text x={LR.X0 + 22} y={LR.LEGEND_Y + 3}>
            答对
          </text>
          <line className="lrx__key lrx__key--bad" x1={LR.X0 + 70} y1={LR.LEGEND_Y} x2={LR.X0 + 88} y2={LR.LEGEND_Y} />
          <text x={LR.X0 + 92} y={LR.LEGEND_Y + 3}>
            答错
          </text>
        </g>
      </Board>
      <div className="lrx__read mono">
        {same ? (
          <p className="lrx__row" data-hl="kimi">
            {'Kimi：组内长度都是 '}
            <b data-v="lo">{tok(lo)}</b>
            {'，长度奖励全为 0'}
          </p>
        ) : (
          <p className="lrx__row" data-hl="kimi">
            {'Kimi：组内 '}
            <b data-v="lo">{tok(lo)}</b>
            {' 到 '}
            <b data-v="hi">{tok(hi)}</b>
            {' 个 token，答对从 0.5 降到 −0.5，答错过了 '}
            <b data-v="mid">{tok((lo + hi) / 2)}</b>
            {' 才扣'}
          </p>
        )}
        <p className="lrx__row" data-hl="l1">
          {'L1：目标 '}
          <b data-v="target">{tok(target)}</b>
          {'，每偏 1000 个 token 扣 '}
          <b data-v="per1k">{(1000 * alpha).toFixed(2)}</b>
          {'，偏 '}
          <b data-v="zero">{tok(1 / alpha)}</b>
          {' 个时答对的也只剩 0'}
        </p>
        <p className="lrx__row" data-hl="dapo">
          {'DAPO：'}
          <b data-v="start">{tok(lmax - lcache)}</b>
          {' 个 token 开始扣，'}
          <b data-v="end">{tok(lmax)}</b>
          {' 扣到 −1'}
        </p>
      </div>
    </div>
  );
}

const fmtTok = (v: number): string => String(v * LR_UNIT);

/** 拖动组内长度、目标长度、系数和上限，看三种长度奖励的形状（overthinking 页「图示」） */
export default function LengthRewardExplorer() {
  return (
    <Explorable
      label="三种长度奖励：拖动组内最短和最长长度、目标长度、α、长度上限和缓冲区，看 Kimi k1.5、L1、DAPO 的奖励随回答长度怎么变"
      params={[
        { key: 'lo', label: '组内最短', min: 0, max: 24, initial: LR_INIT.lo, format: fmtTok },
        { key: 'hi', label: '组内最长', min: 24, max: 48, initial: LR_INIT.hi, format: fmtTok },
        { key: 'target', label: '目标长度 N', min: 1, max: 47, initial: LR_INIT.target, format: fmtTok },
        { key: 'alpha', label: 'α', min: 1, max: 10, initial: LR_INIT.alpha, format: (v) => (v / 10000).toFixed(4) },
        { key: 'lmax', label: '长度上限', min: 16, max: 48, initial: LR_INIT.lmax, format: fmtTok },
        { key: 'lcache', label: '缓冲区', min: 1, max: 16, initial: LR_INIT.lcache, format: fmtTok },
      ]}
    >
      {({ lo, hi, target, alpha, lmax, lcache }) => (
        <>
          <LengthRewardPlots lo={lo * LR_UNIT} hi={hi * LR_UNIT} target={target * LR_UNIT} alpha={alpha / 10000} lmax={lmax * LR_UNIT} lcache={lcache * LR_UNIT} />
          <p className="lrx__note">
            {`横轴是回答长度，0 到 ${LR_X_MAX} 个 token。Kimi k1.5 的奖励只在一组回答的最短和最长之间有定义，两者相等时全为 0；L1 的曲线加上了答对的 1 分，低于 −1 的部分没有画；DAPO 的惩罚加在对错的奖励上，本身不看对错。三条曲线按论文的公式精确算出。示意：组内长度、目标长度和系数都是假设的，初始值取 L1 的 α = 0.0003 和 DAPO 的 20480、4096。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
