import { boxLeft, chipX, R1, R1_EDGES, R1_MODELS, R1_SIGNALS, R1_STAGES, R1_STEP_COUNT, rowY, signalsAt, stateAt, type R1State } from '../../lib/r1-pipeline';
import { arrowHead } from '../../lib/viz-layout';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 6 步的标题和说明（顺序和 src/lib/r1-pipeline.ts 的 R1_STAGES 一致） */
export const R1_STEPS: StepDef[] = [
  {
    title: '① R1-Zero：底座直接做 RL',
    caption: '不做 SFT，直接在 DeepSeek-V3-Base 上跑 GRPO。奖励只有规则：答案对错（数学题看答案框，代码题跑测试用例）和格式（推理写在 <think> 和 </think> 之间）。AIME 2024 的 pass@1 从 15.6% 涨到 71.0%（v1），回答越写越长，还出现了反思和验证。',
  },
  {
    title: '② 冷启动：几千条长 CoT 做 SFT',
    caption: 'R1-Zero 的回答可读性差、会混用语言。R1 先收集几千条可读的长 CoT（试过的做法有：用一条长 CoT 当示例的 few-shot 提示、直接让模型写带反思和验证的答案、收集可读格式的 R1-Zero 输出，再由人工后处理），在 V3-Base 上做 SFT，作为 RL 的起点。每条回答最后有一段总结。',
  },
  {
    title: '③ 推理 RL：加上语言一致性',
    caption: '在推理题上做和 R1-Zero 一样的大规模 RL，另加一个语言一致性奖励：CoT 里目标语言的词所占的比例，和答案对错直接相加（v1 只写了这两项）。论文说它让成绩略降，但更符合人的偏好、更好读。',
  },
  {
    title: '④ 拒绝采样 + SFT：从 V3-Base 重新训',
    caption: '用第 ③ 步收敛的模型给每道题采多条回答，只留对的（一部分请 DeepSeek-V3 对照标准答案来判），去掉混用语言、长段落和代码块的 CoT，约 60 万条；再加约 20 万条写作、事实问答、自我认知、翻译这类非推理数据（复用 DeepSeek-V3 的一部分 SFT 数据）。用这约 80 万条在 V3-Base 上训 2 个 epoch。',
  },
  {
    title: '⑤ 全场景 RL：规则奖励加 reward model',
    caption: '再做一轮 RL。推理题照 R1-Zero 用规则奖励；通用数据用 reward model 学人的偏好：有用性只看最后的总结，无害性看整个回答（推理过程和总结）。v2 写出了这一轮的奖励：推理题的规则奖励（答案对错加格式）、通用数据的 reward model 加格式，再加语言一致性，四种信号都用到。得到 DeepSeek-R1，AIME 2024 的 pass@1 是 79.8%。',
  },
  {
    title: '⑥ 蒸馏：小模型只做 SFT',
    caption: '用第 ④ 步那约 80 万条数据直接 SFT 六个 Qwen2.5、Llama 模型（1.5B 到 70B），不做 RL。蒸馏出的 32B 模型 AIME 2024 的 pass@1 是 72.6%；在 32B 的 Qwen 底座上直接做 1 万多步 RL 只有 47.0%。',
  },
];

if (R1_STEPS.length !== R1_STEP_COUNT) throw new Error('R1_STEPS must match R1_STEP_COUNT');

const tone = (s: R1State) => (s === 'now' ? 'accent' : 'muted');

/** 第 step 步的流程图：正在做的一步和它的产物是主色，做过的是灰色实线框，还没做的是虚线框；下面是这一步的起点、数据、奖励和产物 */
export function R1Figure({ step }: { step: number }) {
  const stage = R1_STAGES[step];
  if (!stage) throw new Error(`step ${step} out of range`);
  const on = signalsAt(step);
  return (
    <div className="r1" data-step={step}>
      <Board width={R1.W} height={R1.H} label={`R1 的训练流程第 ${step + 1} 步：${stage.label}，起点 ${stage.from}，得到 ${stage.out}`}>
        {R1_EDGES.map((e) => {
          const s = stateAt(e.step, step);
          const n = e.points.length;
          const [x1, y1] = e.points[n - 2];
          const [x2, y2] = e.points[n - 1];
          const tip = arrowHead(x1, y1, x2, y2, 6);
          const d = `M ${e.points.slice(0, -1).map(([x, y]) => `${x} ${y}`).join(' L ')} L ${tip.base.x} ${tip.base.y}`;
          const cls = ['r1__edge', `r1__edge--${s}`, e.data && 'r1__edge--data'].filter(Boolean).join(' ');
          return (
            <g key={e.id} className={cls} data-edge={e.id}>
              <path className="r1__line" d={d} />
              <polygon className="r1__head" points={tip.points} />
            </g>
          );
        })}
        {R1_MODELS.map((m) => {
          const s = m.step < 0 ? 'done' : stateAt(m.step, step);
          return (
            <Block
              key={m.id}
              x={boxLeft(m.col)}
              y={rowY(m.row)}
              w={R1.BOX_W[m.col]}
              h={R1.BOX_H}
              tone={tone(s)}
              dashed={s === 'todo'}
              label={m.label}
              className={`r1__model r1__model--${s}`}
            />
          );
        })}
        {R1_STAGES.map((st, i) => {
          const s = stateAt(i, step);
          return (
            <Block
              key={st.id}
              x={boxLeft(st.col)}
              y={rowY(st.row)}
              w={R1.BOX_W[st.col]}
              h={R1.BOX_H}
              tone={tone(s)}
              dashed={s === 'todo'}
              label={st.label}
              className={`r1__stage r1__stage--${s}`}
            />
          );
        })}
        {R1_SIGNALS.map((sig, i) => (
          <Block
            key={sig.key}
            x={chipX(i)}
            y={R1.CHIP_Y}
            w={R1.CHIP_W}
            h={R1.CHIP_H}
            tone={on.has(sig.key) ? 'accent' : 'muted'}
            hl={sig.hl}
            label={sig.label}
            className={on.has(sig.key) ? 'r1__chip r1__chip--on' : 'r1__chip'}
          />
        ))}
      </Board>
      <div className="r1__read">
        <p data-r1="from">
          {'起点：'}
          <b data-v="from">{stage.from}</b>
        </p>
        <p data-r1="data">
          {'数据：'}
          <b data-v="data">{stage.data}</b>
        </p>
        <p data-r1="reward">
          {'奖励：'}
          <b data-v="reward">{stage.reward}</b>
        </p>
        <p data-r1="out">
          {'得到：'}
          <b data-v="out">{stage.out}</b>
        </p>
      </div>
      <p className="r1__note">实线箭头是接着训这个模型，虚线箭头只传数据。最下面一排是这一步用到的信号：规则判的答案对错、格式、语言一致性，以及模型打分（reward model，或请 DeepSeek-V3 判）。</p>
    </div>
  );
}

/** r1-style-rl 页「图示」的分步动画：从底座到 R1-Zero、R1 和蒸馏小模型 */
export default function R1Stepper() {
  return (
    <Stepper label="DeepSeek-R1 的训练流程：R1-Zero、冷启动、推理 RL、拒绝采样加 SFT、全场景 RL 和蒸馏，每一步的起点、数据和奖励" steps={R1_STEPS}>
      {(step) => <R1Figure step={step} />}
    </Stepper>
  );
}
