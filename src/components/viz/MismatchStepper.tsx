import { MM, MM_ROWS, MM_STEP_COUNT, mmFmt, mmFrame, mmX, mmY, outOfRange } from '../../lib/mismatch';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 5 步的标题和说明（顺序和 src/lib/mismatch.ts 的 mmFrame 一致） */
export const MM_STEPS: StepDef[] = [
  { title: 'sampler 用 w_k 生成', caption: '推理引擎（vLLM、SGLang 这类）用权重 w_k 采样出一条回答，同时返回每个 token 的概率 μ。' },
  { title: 'trainer 用同一个 w_k 重算', caption: '训练引擎（FSDP、Megatron 这类）在同一份权重上重算概率 π。kernel、归约顺序和精度不同，π 和 μ 对不上：多数 token 的 ρ = π/μ 接近 1，y4 的是 6。这是引擎的数值差。' },
  { title: 'trainer 已经更新到 w_k+2', caption: '一批回答分成几个 mini-batch 更新，或者异步生成时，trainer 已经走了两步：r = π′/π 是 PPO 的比值，叫 policy lag，由 clip 管。' },
  { title: '用 TIS 或 mask 修正 ρ', caption: 'TIS 把 ρ 截到 C = 5，y4 的权重从 6 变成 5；mask 把 ρ 落在 [0.5, 5] 之外的 token 置 0。整条回答的 ρ 是 6 个 ρ 之积 6.05，超过 5：序列级 TIS 截到 5，序列级 mask 丢掉整条回答。' },
  { title: 'lag 超过预算：刷新 sampler', caption: '把 w_k+2 同步给推理引擎，lag 归零，r 全是 1。引擎的数值差还在，y4 的 ρ 是 7，修正照样要做。' },
];

if (MM_STEPS.length !== MM_STEP_COUNT) throw new Error('MM_STEPS must match MM_STEP_COUNT');

const SEQ_ROWS = new Set(['rho', 'tis', 'mask']);

/** 第 step 步时这条回答的各行：μ、π、ρ、π′、r、TIS、mask；最右一列是整条回答（∏）的比值和权重 */
export function MismatchFigure({ step }: { step: number }) {
  const f = mmFrame(step);
  const rho = f.rows.find((r) => r.key === 'rho')!;
  const seqWarn = outOfRange(rho.seq!);
  return (
    <div className="mm" data-step={step}>
      <Board width={MM.W} height={MM.H} label={`训推不一致第 ${step + 1} 步：sampler 在 ${f.sampler}，trainer 在 ${f.trainer}`}>
        <text className="mm__ver" data-v="sampler" x={MM.LX} y={MM.VY}>
          {`sampler：${f.sampler}`}
        </text>
        <text className="mm__ver" data-v="trainer" x={MM.X0 + 3 * MM.PITCH} y={MM.VY}>
          {`trainer：${f.trainer}`}
        </text>
        {f.rows[0].cells.map((_, j) => (
          <text key={j} className="mm__head" x={mmX(j) + MM.CW / 2} y={MM.HY} textAnchor="middle">
            {`y${j + 1}`}
          </text>
        ))}
        <text className="mm__head" x={MM.SX + MM.CW / 2} y={MM.HY} textAnchor="middle">
          ∏
        </text>
        {f.rows.map((row, i) => {
          const hl = MM_ROWS[i].hl;
          return (
            <g key={row.key} className="mm__row" data-row={row.key} data-hl={hl}>
              <text className="mm__name" x={MM.LX} y={mmY(i) + MM.CH / 2} dominantBaseline="central">
                {MM_ROWS[i].label}
              </text>
              {row.cells.map((v, j) => {
                const warn = row.shown && SEQ_ROWS.has(row.key) && outOfRange(rho.cells[j]);
                const cls = ['mm__cell', warn && 'mm__cell--warn', !row.shown && 'mm__cell--empty'].filter(Boolean).join(' ');
                return (
                  <Block
                    key={j}
                    x={mmX(j)}
                    y={mmY(i)}
                    w={MM.CW}
                    h={MM.CH}
                    tone={row.fresh && !warn ? 'accent' : 'muted'}
                    dashed={!row.shown}
                    label={row.shown ? mmFmt(v) : undefined}
                    className={cls}
                  />
                );
              })}
            </g>
          );
        })}
        <g className="mm__seq" data-hl="seq">
          {f.rows.map((row, i) => {
            if (row.seq === undefined) return null;
            const warn = row.shown && seqWarn;
            const cls = ['mm__cell', `mm__seqcell mm__seqcell--${row.key}`, warn && 'mm__cell--warn', !row.shown && 'mm__cell--empty'].filter(Boolean).join(' ');
            return (
              <Block
                key={row.key}
                x={MM.SX}
                y={mmY(i)}
                w={MM.CW}
                h={MM.CH}
                tone={row.fresh && !warn ? 'accent' : 'muted'}
                dashed={!row.shown}
                label={row.shown ? mmFmt(row.seq) : undefined}
                className={cls}
              />
            );
          })}
        </g>
      </Board>
      <p className="mm__note">
        μ 是 sampler 采样时给的概率，π 是 trainer 在同一份权重上重算的概率，π′ 是 trainer 现在的权重给的概率。TIS = min(ρ, 5)；mask 把 ρ 落在 [0.5, 5] 之外的 token 置 0。∏ 一列是整条回答的比值和权重，序列级 mask 只设上限 5。概率是示意。
      </p>
    </div>
  );
}

/** train-inference-mismatch 页「图示」的分步动画：数值差和 policy lag 从哪来、怎么修 */
export default function MismatchStepper() {
  return (
    <Stepper label="训推不一致：sampler 和 trainer 给同一条回答的概率，从采样、重算、lag、修正到刷新" steps={MM_STEPS}>
      {(step) => <MismatchFigure step={step} />}
    </Stepper>
  );
}
