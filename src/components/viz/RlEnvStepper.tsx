import {
  REX,
  RE_RETOK,
  RE_SAMPLED,
  RE_TRUNC,
  reCounts,
  reFmt,
  reLabel,
  reRowY,
  reSegs,
  reSum,
  reTokW,
  reTokX,
  RE_LOGP,
  type ReSeg,
} from '../../lib/rl-env-interface';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 8 步：3 轮的 rollout 一段一段出来，两种结束，单轮的特例，重新分词的陷阱 */
export const RE_STEP_DEFS: StepDef[] = [
  {
    title: '① reset：题目是第一个观测 o₀',
    caption:
      'reset() 返回第一个观测 o₀，这里就是题目 (17 + 25) × 3（真实的环境前面还有系统提示和工具说明）。每个块是一个 token，块下面的数字是 loss mask：o₀ 是环境给的、不是策略写的，mask 是 0（灰色虚线框）。',
  },
  {
    title: '② 策略写第一轮 a₀',
    caption:
      '策略看到 s₀ = o₀，写出一整轮回答 a₀：调用计算器 <calc>17+25</calc>。一轮回答是 MDP 里的一个动作，里面的 token 是策略采样的，mask 是 1（主色框）。采样时同时记下每个 token 的 id 和 log π（读数第 2 行是它们的和）。',
  },
  {
    title: '③ 环境执行，观测 o₁ 拼回上下文',
    caption:
      'step(a₀) 执行计算器，返回观测 o₁ = <result>42</result>、reward r₀ = 0，terminated 和 truncated 都是 False。观测单独分词、接在后面，mask 是 0：它是环境写的，对它求 log π 的梯度，等于让策略学着生成工具的输出。',
  },
  {
    title: '④ 第二轮：再调一次计算器',
    caption:
      's₁ 是到目前为止的整个上下文 o₀ a₀ o₁。策略算 42 × 3，观测 o₂ = <result>126</result>。状态还有一部分在环境里（这里只是计算器，真实的环境是沙箱里的文件、数据库），策略只看得到对话历史，所以是部分可观测的。',
  },
  {
    title: '⑤ 第三轮：提交答案，terminated',
    caption:
      '策略写 <answer>126</answer>，环境判对：r₂ = 1，terminated = True。到了终止状态，后面不会再有 reward，价值目标就是 r₂，不再加 γV。整条轨迹里三轮回答的 mask 是 1，题目和两次观测是 0；最后一轮也要算进去。',
  },
  {
    title: '⑥ 另一种结束：轮数用完，truncated',
    caption:
      '同一个环境把轮数上限设成 2：第二轮还是在调计算器，没给答案，step 返回 truncated = True、terminated = False、r₁ = 0。截断不是终止，s₂ 之后本来还能接着做，价值目标要接上 γV(s₂)。这里的 reward 都不小于 0，把截断当成终止、目标写成 r₁，价值会被估低。上下文装不下、超时也按截断算。',
  },
  {
    title: '⑦ 单轮 RLVR：只有一轮的特例',
    caption:
      '轮数上限是 1、策略直接写答案：o₀ 之后只有一个动作 a₀，提交就 terminated，reward 由 verifier（验证器）给。单轮的 RLVR 就是这个设定，环境退化成一步就结束的 bandit；多轮环境多出来的是中间的观测、它们的 mask 和每一轮的 reward。',
  },
  {
    title: '⑧ 重新分词的陷阱',
    caption:
      '第 ⑤ 步里策略把 126 写成了 12 和 6 两个 token（采样不保证和分词器的切法一样）。训练端要是把文字解码、再重新分词，得到的是一个 token 126：同一段文字两种切法，log π 之和从 −1.7 变成 −3.0，权重一样，比值也不是 1。所以要记下采样时的 token id 和 log π，训练直接用；观测单独分词以后接在后面。',
  },
];

/** 一个 token 块：mask 1 是主色框，0 是灰色虚线框 */
function Tok({ tok, x, y, act, warn, min }: { tok: string; x: number; y: number; act: boolean; warn?: boolean; min?: number }) {
  const w = reTokW(tok, min);
  const cls = ['rex__tok', act ? 'rex__tok--act' : 'rex__tok--obs', warn && 'rex__tok--warn'].filter(Boolean).join(' ');
  return (
    <g className={cls}>
      <rect x={x} y={y} width={w} height={REX.TH} rx={2} />
      <text className="rex__t" x={x + w / 2} y={y + 10} textAnchor="middle">
        {tok}
      </text>
    </g>
  );
}

/** 块下面的一个数（mask 或第 ⑧ 步的 log π），垫一块透明的命中区 */
function Under({ tok, x, y, text, min }: { tok: string; x: number; y: number; text: string; min?: number }) {
  const w = reTokW(tok, min);
  return (
    <g className="rex__under">
      <rect className="rex__hit" x={x} y={y + REX.TH + 1} width={w} height={11} />
      <text className="rex__m" x={x + w / 2} y={y + 24} textAnchor="middle">
        {text}
      </text>
    </g>
  );
}

function Row({ seg, i }: { seg: ReSeg; i: number }) {
  const y = reRowY(i);
  const xs = reTokX(seg.toks);
  return (
    <g className={`rex__seg rex__seg--${seg.role}`} data-seg={seg.key}>
      <g className="rex__toks" data-hl={seg.role === 'obs' ? 'obs' : 'logp'}>
        <text className="rex__lab" x={REX.LX} y={y + 10}>
          {reLabel(seg.key)}
        </text>
        {seg.toks.map((t, j) => (
          <Tok key={j} tok={t} x={xs[j]} y={y} act={seg.mask[j] === 1} />
        ))}
      </g>
      <g className="rex__masks" data-hl="mask">
        {seg.toks.map((t, j) => (
          <Under key={j} tok={t} x={xs[j]} y={y} text={String(seg.mask[j])} />
        ))}
      </g>
    </g>
  );
}

/** 第 ①–⑦ 步的结束行 */
function endText(step: number): { text: string; trunc: boolean } | null {
  if (step === 4) return { text: 'terminated = True，r₂ = 1', trunc: false };
  if (step === 5) return { text: 'truncated = True，terminated = False，r₁ = 0', trunc: true };
  if (step === 6) return { text: 'terminated = True，r₀ = 1', trunc: false };
  return null;
}

function Rollout({ step }: { step: number }) {
  const segs = reSegs(step);
  const end = endText(step);
  return (
    <>
      {segs.map((s, i) => (
        <Row key={s.key} seg={s} i={i} />
      ))}
      {end && (
        <text className={end.trunc ? 'rex__end rex__end--trunc' : 'rex__end'} data-hl="done" x={REX.X0} y={reRowY(segs.length) + REX.END_DY}>
          {end.text}
        </text>
      )}
    </>
  );
}

/** 第 ⑧ 步：采样时的两个 token 和重新分词的一个 token，块下面是 log π */
function Retok() {
  const rows = [
    { lab: '采样', toks: RE_SAMPLED, hl: 'logp', cls: 'rex__seg rex__seg--sampled' },
    { lab: '重新分词', toks: RE_RETOK, hl: 'retok', cls: 'rex__seg rex__seg--retok' },
  ];
  return (
    <>
      {rows.map((r, i) => {
        const y = reRowY(i);
        const xs = reTokX(r.toks, REX.X0_TRAP, REX.TRAP_MIN);
        return (
          <g key={r.lab} className={r.cls} data-hl={r.hl}>
            <text className="rex__lab" x={REX.LX} y={y + 10}>
              {r.lab}
            </text>
            {r.toks.map((t, j) => (
              <Tok key={j} tok={t} x={xs[j]} y={y} act warn={!RE_RETOK.includes(t) || !RE_SAMPLED.includes(t)} min={REX.TRAP_MIN} />
            ))}
            {r.toks.map((t, j) => (
              <Under key={`u${j}`} tok={t} x={xs[j]} y={y} text={reFmt(RE_LOGP[t])} min={REX.TRAP_MIN} />
            ))}
          </g>
        );
      })}
      <text className="rex__note" x={REX.LX} y={reRowY(2) + REX.END_DY}>
        两行解码出来是同一段文字：&lt;answer&gt;126&lt;/answer&gt;
      </text>
    </>
  );
}

function Readouts({ step }: { step: number }) {
  if (step === 7) {
    const a = reSum(RE_SAMPLED.map((t) => RE_LOGP[t]));
    const b = reSum(RE_RETOK.map((t) => RE_LOGP[t]));
    return (
      <>
        <p className="rex__row" data-hl="logp">
          {'采样时（12、6 两个 token）：Σ log π = '}
          <b data-v="sampled">{reFmt(a)}</b>
        </p>
        <p className="rex__row" data-hl="retok">
          {'重新分词（126 一个 token）：Σ log π = '}
          <b data-v="retok">{reFmt(b)}</b>
        </p>
        <p className="rex__row">
          {'同一份权重算出的比值 exp(−3.0 + 1.7) = '}
          <b data-v="ratio">{Math.exp(b - a).toFixed(2)}</b>
        </p>
      </>
    );
  }
  const c = reCounts(reSegs(step));
  const done =
    step === 0
      ? '刚 reset，还没有 reward'
      : step === 1
        ? 'a₀ 写完，交给环境执行'
        : step <= 3
          ? `r${'₀₁'[step - 2]} = 0，terminated = False，truncated = False`
          : step === 4
            ? '终止：价值目标 r₂（不加 γV）'
            : step === 5
              ? `截断（上限 ${RE_TRUNC.rewards.length} 轮）：价值目标 r₁ + γV(s₂)`
              : '终止：价值目标 r₀';
  return (
    <>
      <p className="rex__row" data-hl="mask">
        {'loss mask：1 的 token '}
        <b data-v="mask1">{String(c.mask1)}</b>
        {' 个，0 的 '}
        <b data-v="mask0">{String(c.mask0)}</b>
        {' 个'}
      </p>
      <p className="rex__row" data-hl="logp">
        {'mask 为 1 的 Σ log π = '}
        <b data-v="logp">{reFmt(c.logp)}</b>
      </p>
      <p className="rex__row" data-hl="done">
        <b data-v="done">{done}</b>
      </p>
    </>
  );
}

/**
 * 第 step 步：①–⑤ 是 3 轮的 rollout（每段一行，o 是观测、a 是策略写的一轮，块下面是 loss mask），⑥ 轮数上限 2 时的截断，⑦ 单轮，⑧ 重新分词。
 * 联动 key：obs（观测那几行的块 ↔ rollout 里观测单独分词的一行）、mask（块下面的 mask 和第 1 行读数 ↔ 记 mask 的一行）、logp（策略写的那几行的块、第 2 行读数、第 ⑧ 步采样的一行 ↔ 记 log π 的一行）、
 * done（结束行和第 3 行读数 ↔ step 里算 truncated 的一行）、retok（第 ⑧ 步重新分词的一行 ↔ 按记下的 id 重算 log π 的一行）。
 */
export function RlEnvFigure({ step }: { step: number }) {
  return (
    <div className="rex" data-step={step}>
      <Board width={REX.W} height={REX.H} label={`多轮环境第 ${step + 1} 步：${RE_STEP_DEFS[step].title}`}>
        {step === 7 ? <Retok /> : <Rollout step={step} />}
      </Board>
      <div className="rex__read mono">
        <Readouts step={step} />
      </div>
    </div>
  );
}

/** rl-env-interface 页「图示」：玩具计算器环境里的一条 3 轮 rollout 和它的 loss mask，八步 */
export default function RlEnvStepper() {
  return (
    <Stepper label="多轮环境：玩具计算器环境里的一条 3 轮 rollout，每个 token 的 loss mask，terminated 和 truncated 两种结束，单轮的特例和重新分词的陷阱" steps={RE_STEP_DEFS}>
      {(step) => <RlEnvFigure step={step} />}
    </Stepper>
  );
}
