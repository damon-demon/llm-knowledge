import {
  edgeEnds,
  MG,
  MLP_EDGES,
  MLP_EQ,
  MLP_FORWARD,
  MLP_LABEL,
  MLP_ORDER,
  MLP_POS,
  MLP_STEP_COUNT,
  MLP_USES,
  mlpCurrent,
  mlpPhase,
  type MlpNode,
  type Phase,
} from '../../lib/mlp-graph';
import { Arrow } from './primitives/Arrow';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 9 步的标题和说明（顺序和 src/lib/mlp-graph.ts 的 MLP_ORDER 一致） */
export const MLP_STEPS: StepDef[] = [
  { title: 'forward ①：第一层线性', caption: 'x 是 (B, D) 的一批输入。z₁ = x·W₁ + b₁，形状 (B, H)。x 要留在 cache 里，最后算 dW₁ 要用。' },
  { title: 'forward ②：ReLU', caption: 'h = max(z₁, 0)。z₁ 也要存下来（或者只存 z₁ > 0 的掩码），反传时靠它决定梯度能不能通过。' },
  { title: 'forward ③：第二层线性', caption: 'z₂ = h·W₂ + b₂，形状 (B, C)，就是 logits。h 也要存，算 dW₂ 要用。' },
  { title: 'forward ④：softmax + 交叉熵', caption: 'L 是交叉熵（cross-entropy，图中连线上缩写为 CE）：每个样本 −log softmax(z₂)[y] 的平均。先减掉每行的最大值再取指数，避免溢出。' },
  { title: 'backward ①：loss 对 logits 的梯度', caption: 'softmax 和交叉熵合起来求导，结果很简单：dz₂ = (softmax(z₂) − Y) / B，Y 是 one-hot 标签。每一行加起来都是 0。cache 里存的是 softmax 的输出 p（图里记在 z₂ 上）。' },
  { title: 'backward ②：第二层的参数梯度', caption: 'dW₂ = hᵀ·dz₂，db₂ 是 dz₂ 沿 batch 求和。形状和 W₂、b₂ 完全一样，这是手写时最先该检查的地方。' },
  { title: 'backward ③：传回隐藏层', caption: 'dh = dz₂·W₂ᵀ。线性层的反传就是乘转置：对输入的梯度右乘 Wᵀ，对权重的梯度左乘输入的转置。' },
  { title: 'backward ④：穿过 ReLU', caption: 'dz₁ = dh ⊙ 1[z₁ > 0]。forward 时被截成 0 的单元，梯度也是 0；对所有输入都为 0 的神经元就是「死掉」的 ReLU。' },
  { title: 'backward ⑤：第一层的参数梯度', caption: 'dW₁ = xᵀ·dz₁，db₁ 是 dz₁ 沿 batch 求和。x 是输入，不需要它的梯度，反传到这里结束。' },
];

if (MLP_STEPS.length !== MLP_STEP_COUNT) throw new Error('MLP_STEPS must match MLP_STEP_COUNT');

function Node({ id, phase, used }: { id: MlpNode | 'x'; phase: Phase; used: boolean }) {
  const p = MLP_POS[id];
  return (
    <Block
      x={p.x - MG.NW / 2}
      y={MG.ROWS[p.row]}
      w={MG.NW}
      h={MG.NH}
      tone={phase === 'now' ? 'accent' : 'muted'}
      dashed={phase === 'todo'}
      hl={id === 'x' ? undefined : id}
      label={MLP_LABEL[id]}
      className={`mlpg__node mlpg__node--${phase}${used ? ' mlpg__node--used' : ''}`}
    />
  );
}

/**
 * 两层 MLP 的计算图在第 step 步时的状态：上行是 forward 的值，中间一行是反传的梯度，下行是参数梯度。
 * 正在算的节点和它的入边用主色，算好的用灰色，还没算的画成虚线框；backward 这一步要读的 forward 值描一圈主色边。
 * 联动 key：z1、h、z2、loss、dz2、dw2、dh、dz1、dw1。
 */
export function MlpGraphFigure({ step }: { step: number }) {
  const cur = mlpCurrent(step);
  const uses = new Set(MLP_USES[cur] ?? []);
  const backward = step >= MLP_FORWARD;
  return (
    <div className="mlpg" data-pass={backward ? 'backward' : 'forward'}>
      <Board width={MG.W} height={MG.H} label={`两层 MLP 的计算图，第 ${step + 1} 步：${MLP_EQ[cur]}`}>
        <text className="mlpg__row" x={0} y={MG.ROWS[0] - 5}>
          forward
        </text>
        <text className="mlpg__row" x={0} y={MG.ROWS[1] + MG.NH / 2} dominantBaseline="central">
          backward
        </text>
        {MLP_EDGES.map((e) => {
          const phase = mlpPhase(e.to, step);
          return (
            <Arrow
              key={`${e.from}-${e.to}`}
              {...edgeEnds(e)}
              tone={phase === 'now' ? 'accent' : 'muted'}
              dashed={phase === 'todo'}
              label={e.op}
            />
          );
        })}
        <Node id="x" phase="done" used={uses.has('x')} />
        {MLP_ORDER.map((n) => (
          <Node key={n} id={n} phase={mlpPhase(n, step)} used={uses.has(n)} />
        ))}
        <text className="mlpg__eq" x={MG.W / 2} y={MG.EQ} textAnchor="middle">
          {MLP_EQ[cur]}
        </text>
      </Board>
    </div>
  );
}

/** mlp-backprop 页「图示」的分步动画：两层 MLP 先 forward 4 步、再 backward 5 步 */
export default function MlpBackpropStepper() {
  return (
    <Stepper label="两层 MLP 的 forward 和 backward：每一步算出计算图里的一个节点" steps={MLP_STEPS}>
      {(step) => <MlpGraphFigure step={step} />}
    </Stepper>
  );
}
