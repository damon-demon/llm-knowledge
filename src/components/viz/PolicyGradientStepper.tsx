import {
  PG,
  PG_ANSWERS,
  PG_SAMPLES,
  PG_VOCAB,
  pgBar,
  pgExact,
  pgFmt,
  pgInitLogits,
  pgLogProb,
  pgObjective,
  pgObjectiveKl,
  pgPanel,
  pgPerToken,
  pgProb,
  pgReinforce,
  pgReward,
  pgRowY,
  pgScore,
  pgSft,
  pgSurrogate,
  pgTokenRewards,
  pgVariance,
  pgVec,
} from '../../lib/policy-gradient';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 6 步：精确的梯度 → score function → REINFORCE 的估计 → reward-to-go → 代理 loss → 只在对的回答上做 SFT */
export const PG_STEP_DEFS: StepDef[] = [
  {
    title: '① 9 条回答和精确的梯度',
    caption:
      '词表只有 A、B、C，回答长 2 个 token。策略是两层 softmax：第 1 个 token 用一组 logits z₁（3 个数），第 2 个 token 按第 1 个 token 各用一行 logits，共 12 个参数。verifier 判对 AB、BA、BC、CA、CC 这 5 条（R = 1），其余 R = 0。回答只有 9 条，目标 J = Σ π(y)R(y) 能精确算出来；右边灰色的柱子是 J 对 z₁ 的精确梯度。策略和 reward 都是编的，示意。',
  },
  {
    title: '② score function',
    caption:
      '∇log π(y) 叫 score function。log softmax 对 logits 的梯度是 one-hot 减去概率，所以第 1 个 token 是 A 的回答，z₁ 那一部分是 (1, 0, 0) − (0.5, 0.3, 0.2)。按 π 平均，score 的期望是 0；乘上 R 再按 π 平均，正好是灰色的精确梯度。这是对数导数技巧；按第 1 个 token 把两项归并，就是策略梯度定理的写法（每个状态的权重乘 Q 值再乘 ∇π）。',
  },
  {
    title: '③ REINFORCE：用 4 条样本估计',
    caption:
      '回答一多就枚举不了，只能采样。这里固定用 4 条样本 AA、BA、CC、AC（表里标出的几行），把 R ∇log π 平均，得到主色的柱子。它的期望等于精确梯度（对 ∇J 无偏），但一次的估计离精确值不近；两条错的回答 R = 0，对估计没有贡献。',
  },
  {
    title: '④ reward-to-go：每个 token 只乘它之后的 reward',
    caption:
      '只有结果奖励时，每个 token 之后的 reward 加起来都是 R，reward-to-go 什么也不改。这一步给每个 token 加上 KL 惩罚 −β log(π / π_ref) 当 reward（β = 0.5，π_ref 是均匀分布，惩罚不求导），目标变成 J_β，灰色的柱子换成它的精确梯度。reward-to-go 让第 2 个 token 的 score 只乘它自己的 reward，去掉第 1 个 token 的惩罚 r₁（表里那一列）。z₁ 的部分两种做法一样，所以主色的柱子只画一组；两种做法的期望也一样，在这个例子里单条样本的估计的方差从 0.755 降到 0.732。',
  },
  {
    title: '⑤ 代理 loss',
    caption:
      '实现时写一个 loss L = −mean(R · log π(y))，把 R 当常数交给自动求导，梯度就是第 ③ 步的估计取负号。给每条的 R 都加 1，L 从 1.004 变成 2.885，这一次的估计也变了（主色的柱子），期望的梯度却不变。L 的值不说明策略好不好，不能当成普通的 loss 看它降了多少。',
  },
  {
    title: '⑥ 只在对的回答上做 SFT',
    caption:
      '把 4 条样本里对的 BA、CC 留下来做 SFT（最大化它们的 log π），方向是第 ③ 步的估计除以对的比例 Ĵ = 0.5。灰色的柱子换成 ∇log J = ∇J / J，方向和 ∇J 一样，长短是它的 1/J 倍。只训对的回答，样本多时估的是 log J 的梯度：对的比例越低，同一个方向放大得越多。',
  },
];

/** 表里第 4 列的表头 */
const COL_HEAD = ['π(y)R(y)', '∇log π 的 z₁ 部分', 'R ∇log π（样本）', 'r₁ = −β log(π / π_ref)', 'log π(y)（样本）', 'SFT 用不用（样本）'];

/** 每一步的行带哪个联动 key（null 是不带），以及第 4 列写什么 */
function cell(step: number, y: string): { text: string; hl: string | null } {
  const th = pgInitLogits();
  const sampled = PG_SAMPLES.includes(y);
  if (step === 0) return { text: pgFmt(pgProb(th, y) * pgReward(y), 2), hl: null };
  if (step === 1) return { text: pgVec(pgScore(th, y).z1, 1), hl: 'score' };
  if (step === 3) return { text: pgFmt(pgTokenRewards(th, y)[0], 2), hl: 'rtg' };
  if (!sampled) return { text: '', hl: null };
  if (step === 2) return { text: pgVec(pgScore(th, y).z1.map((v) => pgReward(y) * v), 1), hl: 'est' };
  if (step === 4) return { text: pgFmt(pgLogProb(th, y)), hl: 'loss' };
  return pgReward(y) === 1 ? { text: '用', hl: 'sft' } : { text: '不用', hl: null };
}

/** 主色柱子的联动 key */
const EST_KEY = [null, null, 'est', 'rtg', 'est', 'sft'];

function Table({ step }: { step: number }) {
  return (
    <g className="pgs__table">
      <text className="pgs__head" x={PG.COL_Y} y={14}>
        回答
      </text>
      <text className="pgs__head" x={PG.COL_P} y={14}>
        π(y)
      </text>
      <text className="pgs__head" x={PG.COL_R} y={14}>
        R
      </text>
      <text className="pgs__head" x={PG.COL_C} y={14}>
        {COL_HEAD[step]}
      </text>
      {PG_ANSWERS.map((y, n) => {
        const c = cell(step, y);
        const sample = step >= 2 && PG_SAMPLES.includes(y);
        const cls = ['pgs__row', sample ? 'pgs__row--sample' : '', pgReward(y) === 1 ? 'pgs__row--ok' : '']
          .filter(Boolean)
          .join(' ');
        return (
          <g key={y} className={cls} data-y={y} data-hl={c.hl ?? undefined}>
            <rect x={PG.ROW_X} y={pgRowY(n) - 10} width={PG.ROW_W} height={PG.ROW_H - 1} rx={2} />
            <text className="pgs__y" x={PG.COL_Y} y={pgRowY(n)}>
              {y}
            </text>
            <text className="pgs__p" x={PG.COL_P} y={pgRowY(n)}>
              {pgFmt(pgProb(pgInitLogits(), y), 2)}
            </text>
            <text className="pgs__r" x={PG.COL_R} y={pgRowY(n)}>
              {String(pgReward(y))}
            </text>
            <text className="pgs__c" x={PG.COL_C} y={pgRowY(n)}>
              {c.text}
            </text>
          </g>
        );
      })}
    </g>
  );
}

function Bars({ step }: { step: number }) {
  const { exact, est } = pgPanel(step);
  const key = EST_KEY[step];
  return (
    <g className="pgs__bars">
      <text className="pgs__head" x={PG.BAR_CX[1]} y={14} textAnchor="middle">
        对 z₁ 的梯度
      </text>
      <line className="pgs__zero" x1={PG.BAR_CX[0] - 16} y1={PG.ZERO_Y} x2={PG.BAR_CX[2] + 16} y2={PG.ZERO_Y} />
      <g className="pgs__exact" data-hl="exact">
        {exact.map((v, k) => {
          const b = pgBar(v);
          return <rect key={k} className="pgs__bar pgs__bar--exact" data-k={k} x={PG.BAR_CX[k] - PG.BAR_W - 1} y={b.y} width={PG.BAR_W} height={b.h} />;
        })}
      </g>
      {est && (
        <g className="pgs__est" data-hl={key ?? undefined}>
          {est.map((v, k) => {
            const b = pgBar(v);
            return <rect key={k} className="pgs__bar pgs__bar--est" data-k={k} x={PG.BAR_CX[k] + 1} y={b.y} width={PG.BAR_W} height={b.h} />;
          })}
        </g>
      )}
      {PG.BAR_CX.map((x, k) => (
        <text key={k} className="pgs__tick" x={x} y={166} textAnchor="middle">
          {PG_VOCAB[k]}
        </text>
      ))}
      <g className="pgs__legend">
        <rect className="pgs__key pgs__key--exact" x={PG.BAR_CX[0] - 16} y={PG.LEGEND_Y - 7} width={8} height={8} />
        <text x={PG.BAR_CX[0] - 5} y={PG.LEGEND_Y}>
          精确值
        </text>
        <rect className="pgs__key pgs__key--est" x={PG.BAR_CX[1] + 2} y={PG.LEGEND_Y - 7} width={8} height={8} />
        <text x={PG.BAR_CX[1] + 13} y={PG.LEGEND_Y}>
          样本的估计
        </text>
      </g>
    </g>
  );
}

function Readouts({ step }: { step: number }) {
  const th = pgInitLogits();
  const exact = pgExact(th).z1;
  if (step === 0)
    return (
      <>
        <p className="pgs__line">
          {'J = Σ π(y)R(y) = '}
          <b data-v="J">{pgFmt(pgObjective(th))}</b>
        </p>
        <p className="pgs__line" data-hl="exact">
          {'精确梯度 ∂J/∂z₁ = '}
          <b data-v="exact">{pgVec(exact)}</b>
        </p>
      </>
    );
  if (step === 1) {
    const mean0 = PG_ANSWERS.reduce((t, y) => t.map((v, k) => v + pgProb(th, y) * pgScore(th, y).z1[k]), [0, 0, 0]);
    return (
      <>
        <p className="pgs__line" data-hl="score">
          {'Σ π(y) ∇log π(y) = '}
          <b data-v="mean0">{pgVec(mean0)}</b>
        </p>
        <p className="pgs__line" data-hl="exact">
          {'Σ π(y) R(y) ∇log π(y) = '}
          <b data-v="exact">{pgVec(exact)}</b>
        </p>
      </>
    );
  }
  if (step === 2)
    return (
      <>
        <p className="pgs__line" data-hl="est">
          {'4 条样本的估计 = '}
          <b data-v="est">{pgVec(pgReinforce(th, PG_SAMPLES).z1)}</b>
        </p>
        <p className="pgs__line" data-hl="exact">
          {'精确梯度 = '}
          <b data-v="exact">{pgVec(exact)}</b>
        </p>
      </>
    );
  if (step === 3) {
    const full = pgVariance(th, (y) => pgPerToken(th, y, false)).variance;
    const rtg = pgVariance(th, (y) => pgPerToken(th, y, true)).variance;
    return (
      <>
        <p className="pgs__line" data-hl="exact">
          {'J_β = '}
          <b data-v="Jb">{pgFmt(pgObjectiveKl(th))}</b>
          {'，∂J_β/∂z₁ = '}
          <b data-v="exact">{pgVec(pgPanel(3).exact)}</b>
        </p>
        <p className="pgs__line" data-hl="rtg">
          {'单条样本的方差（12 个 logit 加起来）：整条回报 '}
          <b data-v="full">{pgFmt(full)}</b>
          {'，reward-to-go '}
          <b data-v="rtg">{pgFmt(rtg)}</b>
        </p>
      </>
    );
  }
  if (step === 4)
    return (
      <>
        <p className="pgs__line" data-hl="loss">
          {'代理 loss L = '}
          <b data-v="L">{pgFmt(pgSurrogate(th, PG_SAMPLES))}</b>
          {'，R 都加 1 以后 '}
          <b data-v="L1">{pgFmt(pgSurrogate(th, PG_SAMPLES, 1))}</b>
        </p>
        <p className="pgs__line" data-hl="est">
          {'R 都加 1 以后的估计 = '}
          <b data-v="est1">{pgVec(pgReinforce(th, PG_SAMPLES, 1).z1)}</b>
        </p>
      </>
    );
  return (
    <>
      <p className="pgs__line" data-hl="sft">
        {'SFT 的方向 = '}
        <b data-v="sft">{pgVec(pgSft(th, PG_SAMPLES).z1)}</b>
        {'，对的比例 Ĵ = '}
        <b data-v="phat">{String(PG_SAMPLES.filter((y) => pgReward(y) === 1).length / PG_SAMPLES.length)}</b>
      </p>
      <p className="pgs__line" data-hl="exact">
        {'∇log J = ∇J / J = '}
        <b data-v="glog">{pgVec(pgPanel(5).exact)}</b>
      </p>
    </>
  );
}

/**
 * 第 step 步：左边是 9 条回答的表（π(y)、R 和这一步的一列，第 ③ 到 ⑥ 步标出 4 条样本），右边是对 z₁ 的梯度，
 * 灰色是精确值（第 ④ 步换成带 KL 惩罚的 J_β，第 ⑥ 步换成 ∇log J），主色是这一步样本上的估计。
 * 联动 key：score（第 ② 步的 9 行和读数 ↔ score 里 z₁ 那一行）、exact（灰色的柱子和读数 ↔ exact_gradient 里的权重）、
 * est（第 ③、⑤ 步的样本行、主色柱子和读数 ↔ reinforce 里每条的系数）、rtg（第 ④ 步 ↔ per_token 里第 2 个 token 的系数）、
 * loss（第 ⑤ 步的样本行和 loss 的读数 ↔ surrogate_loss 的 return）、sft（第 ⑥ 步留下的两行、主色柱子和读数 ↔ sft_on_correct 里累加的一行）。
 */
export function PolicyGradientFigure({ step }: { step: number }) {
  return (
    <div className="pgs" data-step={step}>
      <Board width={PG.W} height={PG.H} label={`策略梯度第 ${step + 1} 步：${PG_STEP_DEFS[step].title}`}>
        <Table step={step} />
        <Bars step={step} />
      </Board>
      <div className="pgs__read mono">
        <Readouts step={step} />
      </div>
    </div>
  );
}

/** policy-gradient 页「图示」：词表 {A, B, C}、长度 2 的玩具策略上，从精确的梯度走到 REINFORCE、reward-to-go、代理 loss 和只在对的回答上做 SFT，六步 */
export default function PolicyGradientStepper() {
  return (
    <Stepper label="策略梯度：词表 3、长度 2 的玩具策略上的精确梯度、score function、REINFORCE 的估计、reward-to-go、代理 loss 和只在对的回答上做 SFT" steps={PG_STEP_DEFS}>
      {(step) => <PolicyGradientFigure step={step} />}
    </Stepper>
  );
}
