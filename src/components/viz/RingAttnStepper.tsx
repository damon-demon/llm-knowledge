import type { ReactElement } from 'react';
import { CR_KINDS, CR_LAYOUTS, CR_N, CR_STEP_COUNT, CRX, crChunks, crCum, crKind, crOwner, crReadouts, crState, crTime, crWork, crxBar, crxCell, crxTri, type CrCount, type CrKind, type CrLayout } from '../../lib/cp-ring';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

const CHUNKS = 2 * CR_N;
const GPUS = Array.from({ length: CR_N }, (_, r) => r);
const IDX = Array.from({ length: CHUNKS }, (_, i) => i);
const CONTIG_TOTAL = GPUS.map((r) => crCum('contig', r, CR_N - 1).full);
const HEADTAIL_TOTAL = crCum('headtail', 0, CR_N - 1).full;
const [TIME_C, TIME_H] = [crTime('contig', CR_N - 1), crTime('headtail', CR_N - 1)];

/** 5 步的标题和说明：第 1 步是两种切法一共要算的，之后是 ring 的 4 轮 */
export const RING_STEPS: StepDef[] = [
  {
    title: '① 两种切法：每卡两块 query',
    caption: `序列切成 ${CHUNKS} 块，${CR_N} 张卡各拿两块的 Q、K、V。左边按顺序切，GPU r 拿第 2r、2r + 1 块；右边头尾配对，GPU r 拿第 r、${CHUNKS - 1} − r 块（Llama 3 的上下文并行这样切，2407.21783 v3 §3.3.2）。第 q 块 query 只看 k ≤ q 的 key：k < q 是整块，k = q 的对角块按 mask 只算下三角，k > q 不用算。按顺序切时 GPU ${CR_N - 1} 一共 ${CONTIG_TOTAL[CR_N - 1]} 个整块，GPU 0 只有 ${CONTIG_TOTAL[0]} 个；头尾配对每卡都是 ${HEADTAIL_TOTAL} 个。`,
  },
  {
    title: '② 第 1 轮：先算自己的 K、V',
    caption: `每卡先用自己那两块的 K、V，算 1 个整块和 2 个对角块，剩下一块在上三角，不用算。算的同时把这两块 K、V 发给下一张卡（GPU ${CR_N - 1} 发给 GPU 0），收上一张卡的。只要算一块的时间不短于传一块 K、V 的时间，传输就藏在计算后面（2310.01889 v4 §3）。`,
  },
  {
    title: '③ 第 2 轮：按顺序切时 GPU 0 空等',
    caption: `GPU r 手里是 GPU r − 1 的 K、V。按顺序切时，这些 key 都在 GPU 1、GPU 2、GPU 3 的 query 前面，各是 4 个整块；GPU 0 拿到的是 GPU 3 的第 ${crChunks('contig', CR_N - 1).join('、')} 块，全在上三角，这一轮没有要算的。头尾配对时每卡 2 个整块、2 个不用算。`,
  },
  {
    title: '④ 第 3 轮：按顺序切时空等的卡多了一张',
    caption: '按顺序切时 GPU 0、GPU 1 拿到的 key 都在自己的 query 后面，空等；GPU 2、GPU 3 各算 4 个整块。每一轮要等最慢的卡算完（2311.09431 v1 §1），所以按顺序切从第 2 轮起每轮都要 4 个整块的时间，头尾配对每轮仍是 2 个。',
  },
  {
    title: `⑤ 第 ${CR_N} 轮：传了 ${CR_N - 1} 次，算完`,
    caption: `最后一轮收到的 K、V 不再往下传，${CR_N} 轮一共传 ${CR_N - 1} 次。按顺序切一共 ${CONTIG_TOTAL.join('、')} 个整块，每轮等最忙的卡，共 ${TIME_C} 块的时间；头尾配对每卡 ${HEADTAIL_TOTAL} 个整块，共 ${TIME_H} 块的时间，按顺序切是它的 ${TIME_C / TIME_H} 倍（对角块按半块算）。每卡把各轮的结果按每行的 lse 合并，和不切的因果 attention 一样（只差浮点舍入）。`,
  },
];

if (RING_STEPS.length !== CR_STEP_COUNT) throw new Error('RING_STEPS must match CR_STEP_COUNT');

const TITLES: Record<CrLayout, string> = { contig: '按顺序切', headtail: '头尾配对' };
const TAG: Record<CrLayout, string> = { contig: 'c', headtail: 'h' };
const KIND_KEY: readonly (readonly [string, string, number])[] = [
  ['full', '整块', 192],
  ['diag', '对角块', 234],
  ['skip', '不用算', 286],
];
const STATE_KEY: readonly (readonly [string, string, number])[] = [
  ['now', '本轮在算', 4],
  ['done', '之前的轮', 70],
  ['todo', '还没轮到', 136],
  ['held', '拿到但不用算', 202],
];

interface Shape {
  vis: ReactElement;
  hit: ReactElement;
}

/** 一种块在两张网格里的格子和两组条里的那一段：看得见的形状不接指针，每个上面叠一个一样大的透明形状接指针 */
function shapesOf(kind: CrKind, step: number): Shape[] {
  const out: Shape[] = [];
  const bars = (l: CrLayout) => GPUS.map((r) => crxBar(l, r, crCum(l, r, step === 0 ? CR_N - 1 : step - 1)));
  for (const l of CR_LAYOUTS)
    for (const q of IDX)
      for (const k of IDX) {
        if (crKind(q, k) !== kind) continue;
        const st = crState(l, q, k, step);
        const g = crOwner(l, q);
        const id = `${TAG[l]}${q}-${k}`;
        const data = { 'data-l': TAG[l], 'data-q': q, 'data-k': k };
        if (kind === 'diag') {
          const pts = crxTri(l, q);
          out.push({ vis: <polygon key={`v${id}`} className={`crx__cell crx__cell--diag crx__g${g} crx__st--${st}`} points={pts} {...data} />, hit: <polygon key={`h${id}`} className="crx__hit" points={pts} /> });
        } else {
          const b = crxCell(l, q, k);
          // 不用算的块只画 1 宽的描边，描边的中线再往里缩 INSET，外沿正好是方框
          const vis =
            kind === 'full' ? (
              <rect key={`v${id}`} className={`crx__cell crx__cell--full crx__g${g} crx__st--${st}`} x={b.x} y={b.y} width={b.w} height={b.h} {...data} />
            ) : (
              <rect key={`v${id}`} className={`crx__cell crx__cell--skip crx__st--${st}`} x={b.x + CRX.INSET} y={b.y + CRX.INSET} width={b.w - 2 * CRX.INSET} height={b.h - 2 * CRX.INSET} {...data} />
            );
          out.push({ vis, hit: <rect key={`h${id}`} className="crx__hit" x={b.x} y={b.y} width={b.w} height={b.h} /> });
        }
      }
  if (kind === 'skip') return out;
  for (const l of CR_LAYOUTS)
    bars(l).forEach((bar, r) => {
      const seg = kind === 'full' ? bar.full : bar.diag;
      const id = `${TAG[l]}bar${r}`;
      out.push({
        vis: <rect key={`v${id}`} className={`crx__bar crx__bar--${kind} crx__g${r}`} x={seg.x} y={seg.y} width={seg.w} height={seg.h} data-l={TAG[l]} data-r={r} />,
        hit: <rect key={`h${id}`} className="crx__hit" x={seg.x} y={seg.y} width={seg.w} height={seg.h} />,
      });
    });
  return out;
}

/**
 * 第 step 步：左右两张 8 × 8 的块网格（行 query 块 q，列 key 块 k），格子的颜色是这一行的 query 所在的卡；下面每卡一根条，是到这一步累计的计算量。
 * 联动 key：full、diag、skip，各是两张网格里那一种块（full、diag 还有条里的那一段）、它们接指针的透明形状、一行读数；ring 是「手里的 K、V 来自哪张卡」那一行读数。
 * 看得见的格子和条不接指针，每个上面叠一个和它一样大的透明形状接指针（对角块是三角形）；图例没有 key，点亮别的项时变淡。
 */
export function RingAttnFigure({ step }: { step: number }) {
  if (!(Number.isInteger(step) && step >= 0 && step < CR_STEP_COUNT)) throw new Error(`step ${step} out of range`);
  const rd = crReadouts(step);
  const j = step === 0 ? CR_N - 1 : step - 1;
  const work = (l: CrLayout) => GPUS.map((r) => crCum(l, r, j));
  const sets = CR_KINDS.map((kind) => [kind, shapesOf(kind, step)] as const);
  return (
    <div className="crx" data-step={step}>
      <Board width={CRX.W} height={CRX.H} label={`Ring Attention 第 ${step + 1} 步，${RING_STEPS[step].title}；每卡${step === 0 ? '一共' : '累计'}的计算量（对角块记 1/2），按顺序切 ${rd['work-c']}，头尾配对 ${rd['work-h']}；每轮等最忙的卡，共 ${rd['time-c']}\u00a0块和 ${rd['time-h']}\u00a0块的时间`}>
        {CR_LAYOUTS.map((l, li) => (
          <g key={l} className="crx__frame">
            <text className="crx__title" x={CRX.GX[li] + (CHUNKS * CRX.C) / 2} y={CRX.TITLE_Y} textAnchor="middle">
              {TITLES[l]}
            </text>
            {IDX.map((k) => (
              <text key={`k${k}`} className="crx__num" x={CRX.GX[li] + k * CRX.C + CRX.C / 2} y={CRX.COL_Y} textAnchor="middle">
                {String(k)}
              </text>
            ))}
            {IDX.map((q) => (
              <g key={`q${q}`}>
                <rect className={`crx__chip crx__g${crOwner(l, q)}`} x={CRX.GX[li] - 3 - CRX.CHIP} y={CRX.GY + q * CRX.C + (CRX.C - CRX.CHIP) / 2} width={CRX.CHIP} height={CRX.CHIP} />
                <text className="crx__num" x={CRX.GX[li] - 12} y={CRX.GY + q * CRX.C + CRX.C / 2} textAnchor="end" dominantBaseline="central">
                  {String(q)}
                </text>
              </g>
            ))}
            {GPUS.map((r) => {
              const bar = crxBar(l, r, work(l)[r]);
              return (
                <g key={`b${r}`}>
                  <text className="crx__gpu" x={CRX.GX[li] - 4} y={bar.y + CRX.BAR_H / 2} textAnchor="end" dominantBaseline="central">
                    {`GPU ${r}`}
                  </text>
                  <text className="crx__val" x={bar.end + 3} y={bar.y + CRX.BAR_H / 2} dominantBaseline="central">
                    {String(crWork(work(l)[r]))}
                  </text>
                </g>
              );
            })}
          </g>
        ))}
        <text className="crx__title" x={CRX.W / 2} y={CRX.BAR_TITLE_Y} textAnchor="middle">
          每卡的计算量（整块记 1，对角块记 1/2）
        </text>
        {sets.map(([kind, shapes]) => (
          <g key={kind} className={`crx__set crx__set--${kind}`} data-hl={kind}>
            {shapes.map((s) => s.vis)}
            {shapes.map((s) => s.hit)}
          </g>
        ))}
        <g className="crx__key">
          {GPUS.map((r) => (
            <g key={r} className={`crx__pair crx__pair--g${r}`}>
              <rect className={`crx__swatch crx__g${r}`} x={4 + 46 * r} y={CRX.LEGEND_Y - 8} width={8} height={8} />
              <text className="crx__name" x={15 + 46 * r} y={CRX.LEGEND_Y}>
                {`GPU ${r}`}
              </text>
            </g>
          ))}
          {KIND_KEY.map(([k, name, x]) => (
            <g key={k} className={`crx__pair crx__pair--${k}`}>
              {k === 'diag' ? (
                <polygon className="crx__swatch crx__swatch--kind" points={`${x},${CRX.LEGEND_Y - 8} ${x},${CRX.LEGEND_Y} ${x + 8},${CRX.LEGEND_Y}`} />
              ) : (
                <rect className={`crx__swatch crx__swatch--${k === 'skip' ? 'skip' : 'kind'}`} x={x + (k === 'skip' ? 1 : 0)} y={CRX.LEGEND_Y - 8 + (k === 'skip' ? 1 : 0)} width={k === 'skip' ? 6 : 8} height={k === 'skip' ? 6 : 8} />
              )}
              <text className="crx__name" x={x + 11} y={CRX.LEGEND_Y}>
                {name}
              </text>
            </g>
          ))}
          {STATE_KEY.map(([k, name, x]) => (
            <g key={k} className={`crx__pair crx__pair--${k}`}>
              {k === 'held' ? (
                <rect className="crx__swatch crx__swatch--skip crx__st--now" x={x + 1} y={CRX.LEGEND_Y2 - 7} width={6} height={6} />
              ) : (
                <rect className={`crx__swatch crx__swatch--kind crx__st--${k}`} x={x} y={CRX.LEGEND_Y2 - 8} width={8} height={8} />
              )}
              <text className="crx__name" x={x + 11} y={CRX.LEGEND_Y2}>
                {name}
              </text>
            </g>
          ))}
        </g>
      </Board>
      <div className="crx__read">
        {step === 0 ? (
          <>
            <p className="crx__row-read" data-hl="ring">
              {`每卡先只有自己那两块的 K、V；之后每轮发给下一张卡（GPU\u00a0${CR_N - 1} 发给 GPU\u00a00），${CR_N}\u00a0轮传 ${CR_N - 1}\u00a0次`}
            </p>
            <p className="crx__row-read" data-hl="full">
              {'整块（k < q）一共：按顺序切 '}
              <b data-v="full-c-sum">{rd['full-c-sum']}</b>
              {'，头尾配对 '}
              <b data-v="full-h-sum">{rd['full-h-sum']}</b>
            </p>
            <p className="crx__row-read" data-hl="diag">
              {'对角块（k = q，只算下三角）一共：按顺序切 '}
              <b data-v="diag-c-sum">{rd['diag-c-sum']}</b>
              {'，头尾配对 '}
              <b data-v="diag-h-sum">{rd['diag-h-sum']}</b>
            </p>
            <p className="crx__row-read" data-hl="skip">
              {'拿到但不用算的块（k > q）一共：按顺序切 '}
              <b data-v="skip-c-sum">{rd['skip-c-sum']}</b>
              {'，头尾配对 '}
              <b data-v="skip-h-sum">{rd['skip-h-sum']}</b>
            </p>
          </>
        ) : (
          <>
            <p className="crx__row-read" data-hl="ring">
              {`第 ${step}\u00a0轮，GPU\u00a00 到 GPU\u00a0${CR_N - 1} 手里的 K、V 来自 GPU\u00a0`}
              <b data-v="src">{rd.src}</b>
            </p>
            <p className="crx__row-read" data-hl="full">
              {'整块（k < q）本轮：按顺序切 '}
              <b data-v="full-c">{rd['full-c']}</b>
              {'，头尾配对 '}
              <b data-v="full-h">{rd['full-h']}</b>
              {'；累计 '}
              <b data-v="full-c-sum">{rd['full-c-sum']}</b>
              {'、'}
              <b data-v="full-h-sum">{rd['full-h-sum']}</b>
            </p>
            <p className="crx__row-read" data-hl="diag">
              {'对角块（k = q，只算下三角）本轮：按顺序切 '}
              <b data-v="diag-c">{rd['diag-c']}</b>
              {'，头尾配对 '}
              <b data-v="diag-h">{rd['diag-h']}</b>
              {'；累计 '}
              <b data-v="diag-c-sum">{rd['diag-c-sum']}</b>
              {'、'}
              <b data-v="diag-h-sum">{rd['diag-h-sum']}</b>
            </p>
            <p className="crx__row-read" data-hl="skip">
              {'拿到但不用算的块（k > q）本轮：按顺序切 '}
              <b data-v="skip-c">{rd['skip-c']}</b>
              {'，头尾配对 '}
              <b data-v="skip-h">{rd['skip-h']}</b>
            </p>
          </>
        )}
        <p className="crx__row-read">
          {`对角块按半块算，每卡${step === 0 ? '一共' : '累计'}：按顺序切 `}
          <b data-v="work-c">{rd['work-c']}</b>
          {'，头尾配对 '}
          <b data-v="work-h">{rd['work-h']}</b>
          {step === 0 ? `；每轮等最忙的卡，${CR_N}\u00a0轮要 ` : '；每轮等最忙的卡，共 '}
          <b data-v="time-c">{rd['time-c']}</b>
          {'\u00a0块和 '}
          <b data-v="time-h">{rd['time-h']}</b>
          {'\u00a0块的时间'}
        </p>
      </div>
      <p className="crx__note">
        {`示意：${CR_N} 张卡、序列切成 ${CHUNKS} 块，每格是一块 query 对一块 key 的分数，行号旁的色块是这一行的 query 在哪张卡上，要算的格子和条的颜色同它。每根条前一段是整块（每块记 1），后面淡一些的一段是对角块（每块记 1/2）。块数都是数出来的；对角块记半块、每轮的时间按最忙的卡算是本页的规则（块里有 c 个 token 时对角块要算 c(c + 1)/2 个分数，c 大时约一半）。时间只数计算、不算传输（第 2 步说了传输藏得住的条件）。图里只有 Ring Attention：Llama 3 先 all-gather K、V，不绕环；Ulysses 和 Striped Attention 都不在图里。`}
      </p>
    </div>
  );
}

/** context-parallel 页「图示」的分步动画：因果 Ring Attention 在 4 张卡上一轮一轮算哪些块，按顺序切和头尾配对并排 */
export default function RingAttnStepper() {
  return (
    <Stepper label={`因果 Ring Attention：${CR_N} 张卡、序列切成 ${CHUNKS} 块，按顺序切和头尾配对并排，一轮一轮看每卡算哪些块`} steps={RING_STEPS}>
      {(step) => <RingAttnFigure step={step} />}
    </Stepper>
  );
}
