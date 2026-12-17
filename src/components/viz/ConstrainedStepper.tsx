import { softmax } from '../../lib/attention';
import {
  CD,
  CD_ACCEPT,
  CD_EDGES,
  CD_EOS,
  CD_LOGITS0,
  CD_P5,
  CD_STATES,
  CD_VOCAB,
  cdBarY,
  cdChipCx,
  cdChipX,
  cdDistortion,
  cdForced,
  cdIndex,
  cdLabel,
  cdMasked,
  cdSx,
  cdTokenize,
  cdWalk,
  fmt3,
} from '../../lib/constrained-decoding';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 5 步的标题和说明：索引照 Outlines（2307.09702 §3），jump-forward 和重新分词照 SGLang（2312.07104 v2 附录 B.2），分布扭曲照 Grammar-Aligned Decoding（2405.21047）的问题设定 */
export const CD_STEP_DEFS: StepDef[] = [
  {
    title: '① 每个状态下哪些 token 合法：解码前就查好',
    caption:
      '语法是「{"n":」后接一个或多个数字再接「}」，写成按字符走的确定有限自动机：上面 8 个圆是状态，边上写着要读的字符，双圈的 7 是接受状态。词表 10 个 token，「{"」「":」「17」都跨好几个字符。解码前从每个状态起把每个 token 按字符走一遍，走得通就记进索引（下面的表：行是状态，列是 token，格子里是读完走到的状态，空着的不合法，结束符只在接受状态 7 合法）。开始时在状态 0，合法的只有「{」和「{"」（主色的框），另外 8 个被 mask（虚线框）。',
  },
  {
    title: '② mask 作用在 logits 上：不合法的记成负无穷',
    caption:
      '灰色的柱是模型在状态 0 给的概率（logits 是编的）：最大的是「"」，直接取最大会写出一个不合法的开头。mask 把 8 个不合法的 logit 记成负无穷再 softmax，只剩「{"」和「{」，主色的柱是重新归一化以后的概率；greedy 取「{"」。',
  },
  {
    title: '③ 一个 token 跨过好几个状态',
    caption:
      '接着逐个 token 解码，写出「{"」「n」「":」，自动机下面的横条标出每个 token 跨过哪几个状态：「{"」走过 0、1、2，「":」走过 3、4、5。所以建索引时要把每个 token 按字符走完，不能只看第一个字符；只看第一个字符的话，「":」在状态 1 也算合法，可它读到「:」就走不通了。现在到了状态 5，合法的是「1」和「17」。',
  },
  {
    title: '④ 只有一条路时直接拼上（jump-forward）',
    caption:
      '从状态 0 到状态 5，自动机每一步都只有一条边，「{"n":」是唯一的写法，不用问模型。jump-forward 直接把这 5 个字符拼上（警示色的横条），不用模型去选，第 ③ 步逐个解码要调 3 次模型；拼上的 token 留到下一次调用模型时一起算，省下的是串行的解码步数。字符唯一不等于切法唯一：索引里状态 0 下「{」和「{"」都合法，所以拼上的文字要按词表重新分词，这里取最长的合法 token，得到「{"」「n」「":」。到状态 5 又有分叉（写哪个数字），从这里起再问模型。',
  },
  {
    title: '⑤ 每一步各自重新归一化，分布被扭曲',
    caption:
      '状态 5 模型给「"」0.6（它想写成字符串），「1」0.3，「17」0.1；mask 以后「1」0.75，「17」0.25。写了「1」以后模型给「}」0.5，写了「17」以后给 0.9，其余的都给了不合法的 token（数字合法，但模型给的是 0）；写完「}」以后，两边给结束符的概率一样。逐步 mask 只看眼前一步，输出「{"n":1}」占 0.75；按「输出合乎语法」条件化，应该是 0.3 × 0.5 比 0.1 × 0.9，也就是 0.625 比 0.375。',
  },
];

interface Span {
  from: number;
  to: number;
  label: string;
  kind: 'tok' | 'jump';
}

interface Frame {
  state: number;
  spans: Span[];
  bars: { free: number[]; masked: number[] } | null;
  grid: boolean;
}

/** 每一步画什么：当前状态、自动机下面的横条、最下面的柱（第 ②、⑤ 步）或索引（第 ①、③、④ 步） */
export function cdFrame(step: number): Frame {
  const toks = cdTokenize(0, cdForced(0).text);
  const decoded: Span[] = [];
  let s = 0;
  for (const t of toks) {
    const to = cdWalk(s, CD_VOCAB[t] as string)!;
    decoded.push({ from: s, to, label: cdLabel(t), kind: 'tok' });
    s = to;
  }
  const f = cdForced(0);
  if (step === 0) return { state: 0, spans: [], bars: null, grid: true };
  if (step === 1) return { state: 0, spans: [], bars: { free: softmax([...CD_LOGITS0]), masked: cdMasked(0, CD_LOGITS0) }, grid: false };
  if (step === 2) return { state: s, spans: decoded, bars: null, grid: true };
  if (step === 3) return { state: f.to, spans: [{ from: 0, to: f.to, label: f.text, kind: 'jump' }], bars: null, grid: true };
  const logs = CD_P5.map((p) => (p > 0 ? Math.log(p) : -Infinity));
  return { state: s, spans: decoded, bars: { free: [...CD_P5], masked: cdMasked(5, logs) }, grid: false };
}

function Chain({ state }: { state: number }) {
  return (
    <>
      {CD_EDGES.map((e) =>
        e.from === e.to ? (
          <g key={`${e.from}${e.to}`}>
            <path className="cdx__edge" d={`M${cdSx(e.from) - 4},${CD.SY - CD.R + 1} C${cdSx(e.from) - 12},${CD.SY - 26} ${cdSx(e.from) + 12},${CD.SY - 26} ${cdSx(e.from) + 4},${CD.SY - CD.R + 1}`} />
            <text className="cdx__elabel" x={cdSx(e.from)} y={CD.SY - 21} textAnchor="middle">
              {e.label}
            </text>
          </g>
        ) : (
          <g key={`${e.from}${e.to}`}>
            <line className="cdx__edge" x1={cdSx(e.from) + CD.R} y1={CD.SY} x2={cdSx(e.to) - CD.R} y2={CD.SY} />
            <text className="cdx__elabel" x={(cdSx(e.from) + cdSx(e.to)) / 2} y={CD.SY - 4} textAnchor="middle">
              {e.label}
            </text>
          </g>
        ),
      )}
      {Array.from({ length: CD_STATES }, (_, s) => (
        <g key={s} className={s === state ? 'cdx__state cdx__state--on' : 'cdx__state'} data-hl={s === CD_ACCEPT ? 'eos' : undefined} data-s={s}>
          {s === CD_ACCEPT && <circle className="cdx__ring" cx={cdSx(s)} cy={CD.SY} r={CD.R + 2.5} />}
          <circle cx={cdSx(s)} cy={CD.SY} r={CD.R} />
          <text x={cdSx(s)} y={CD.SY + 3} textAnchor="middle">
            {String(s)}
          </text>
        </g>
      ))}
    </>
  );
}

function Readouts({ step }: { step: number }) {
  const legal = [...cdIndex()[0].keys()];
  if (step === 0)
    return (
      <p className="cdx__row" data-hl="index">
        {'状态 0 合法：'}
        <b data-v="legal">{legal.map(cdLabel).join('、')}</b>
        {'；被 mask 的 '}
        <b data-v="masked">{String(CD_VOCAB.length - legal.length)}</b>
        {' 个'}
      </p>
    );
  if (step === 1) {
    const free = softmax([...CD_LOGITS0]);
    const m = cdMasked(0, CD_LOGITS0);
    const top = free.indexOf(Math.max(...free));
    const pick = m.indexOf(Math.max(...m));
    return (
      <>
        <p className="cdx__row">
          {'不加约束取最大：'}
          <b data-v="free">{cdLabel(top)}</b>
          {`（${fmt3(free[top])}），不合法`}
        </p>
        <p className="cdx__row" data-hl="mask">
          {'mask 以后：'}
          <b data-v="pick">{cdLabel(pick)}</b>
          {' '}
          <b data-v="p-pick">{fmt3(m[pick])}</b>
          {`、${cdLabel(0)} `}
          <b data-v="p-other">{fmt3(m[0])}</b>
        </p>
      </>
    );
  }
  const tokIds = cdTokenize(0, cdForced(0).text);
  const toks = tokIds.map(cdLabel).join(' ');
  if (step === 2)
    return (
      <p className="cdx__row" data-hl="walk">
        {'已解码 '}
        <b data-v="decoded">{toks}</b>
        {'，调了 '}
        <b data-v="calls">{String(tokIds.length)}</b>
        {` 次模型，走过 ${cdForced(0).text.length} 个字符，到状态 `}
        <b data-v="state">{String(cdFrame(2).state)}</b>
      </p>
    );
  if (step === 3)
    return (
      <>
        <p className="cdx__row" data-hl="jump">
          {'只有一条路的一段 '}
          <b data-v="forced">{cdForced(0).text}</b>
          {' 直接拼上，选它调了 '}
          <b data-v="calls">0</b>
          {` 次模型（逐个解码要 ${tokIds.length} 次）`}
        </p>
        <p className="cdx__row">
          {'按词表重新分词：'}
          <b data-v="retok">{toks}</b>
        </p>
      </>
    );
  const d = cdDistortion();
  return (
    <>
      <p className="cdx__row" data-hl="mask">
        {'逐步 mask：{"n":1} '}
        <b data-v="m1">{fmt3(d.masked[0])}</b>
        {'，{"n":17} '}
        <b data-v="m17">{fmt3(d.masked[1])}</b>
      </p>
      <p className="cdx__row">
        {'按合乎语法条件化：{"n":1} '}
        <b data-v="c1">{fmt3(d.conditioned[0])}</b>
        {'，{"n":17} '}
        <b data-v="c17">{fmt3(d.conditioned[1])}</b>
      </p>
    </>
  );
}

/**
 * 第 step 步：上面是自动机（当前状态用主色），下面一行横条是已经解码的 token 读过的边（字符在边上）；中间 10 个 token 的框，在当前状态下合法的是主色的实线框；
 * 最下面第 ② 和第 ⑤ 步画概率（灰色是不加约束的，主色是 mask、重新归一化以后的），第 ①、③、④ 步画索引。
 * 联动 key：index（合法的框和索引的格子）、walk（逐个解码的横条）、jump（jump-forward 的横条）、mask（主色的柱和 mask 以后的读数）、eos（接受状态和结束符那一格）。
 */
export function ConstrainedFigure({ step }: { step: number }) {
  const f = cdFrame(step);
  const index = cdIndex();
  const legal = index[f.state];
  return (
    <div className="cdx" data-step={step}>
      <Board width={CD.W} height={CD.H} label={`Constrained decoding 第 ${step + 1} 步：${CD_STEP_DEFS[step].title}`}>
        <Chain state={f.state} />
        {f.spans.map((sp) => (
          <g key={`${sp.from}-${sp.label}`} className={`cdx__span cdx__span--${sp.kind}`} data-hl={sp.kind === 'jump' ? 'jump' : 'walk'}>
            <rect x={cdSx(sp.from) + 1} y={CD.SPAN_Y} width={cdSx(sp.to) - cdSx(sp.from) - 2} height={CD.SPAN_H} rx={2} />
            <text x={(cdSx(sp.from) + cdSx(sp.to)) / 2} y={CD.SPAN_Y + 8} textAnchor="middle">
              {sp.label}
            </text>
          </g>
        ))}
        {CD_VOCAB.map((_, t) => (
          <g key={t} className={legal.has(t) ? 'cdx__chip cdx__chip--ok' : 'cdx__chip cdx__chip--no'} data-hl={legal.has(t) ? (t === CD_EOS ? 'eos' : 'index') : undefined} data-t={t}>
            <rect x={cdChipX(t)} y={CD.CHIP_Y} width={CD.CHIP_W} height={CD.CHIP_H} rx={3} />
            <text x={cdChipCx(t)} y={CD.CHIP_Y + 11} textAnchor="middle">
              {cdLabel(t)}
            </text>
          </g>
        ))}
        {f.bars && (
          <>
            <g className="cdx__free">
              {f.bars.free.map((p, t) => (
                <rect key={t} x={cdChipCx(t) - CD.BAR - 1} y={cdBarY(p)} width={CD.BAR} height={CD.BAR_Y0 - cdBarY(p)} />
              ))}
            </g>
            <g className="cdx__masked" data-hl="mask">
              {f.bars.masked.map((p, t) => (p > 0 ? <rect key={t} data-t={t} x={cdChipCx(t) + 1} y={cdBarY(p)} width={CD.BAR} height={CD.BAR_Y0 - cdBarY(p)} /> : null))}
            </g>
            <line className="cdx__axis" x1={CD.CHIP_X0} y1={CD.BAR_Y0} x2={cdChipX(9) + CD.CHIP_W} y2={CD.BAR_Y0} />
          </>
        )}
        {f.grid &&
          index.map((m, s) => (
            <g key={s}>
              <text className="cdx__rowlabel" x={CD.CHIP_X0 - 4} y={CD.GRID_Y0 + CD.GRID * s + 7.5} textAnchor="end">
                {String(s)}
              </text>
              {[...m.entries()].map(([t, to]) => (
                <text key={t} className="cdx__cell" data-hl={t === CD_EOS ? 'eos' : 'index'} x={cdChipCx(t)} y={CD.GRID_Y0 + CD.GRID * s + 7.5} textAnchor="middle">
                  {`→${to}`}
                </text>
              ))}
            </g>
          ))}
      </Board>
      <div className="cdx__read mono">
        <Readouts step={step} />
      </div>
    </div>
  );
}

/** constrained-decoding 页「图示」：玩具语法和 10 个 token 的词表，五步 */
export default function ConstrainedStepper() {
  return (
    <Stepper label="Constrained decoding：一个按字符走的自动机、10 个 token 的词表，逐步看 mask、跨状态的 token、jump-forward 和分布扭曲" steps={CD_STEP_DEFS}>
      {(step) => <ConstrainedFigure step={step} />}
    </Stepper>
  );
}
