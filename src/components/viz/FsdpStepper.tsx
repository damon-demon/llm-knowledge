import { fsdpFrame, FS, FSDP_STEP_COUNT, heldCount, type CellState } from '../../lib/zero';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

const GPUS = 4;

/** 7 步的标题和说明（顺序和 src/lib/zero.ts 的 fsdpFrame 一致） */
export const FSDP_STEPS: StepDef[] = [
  { title: '起点：每卡只存 1/4', caption: 'FULL_SHARD（ZeRO-3）下，这一层的参数、梯度和优化器状态都切成 4 份，GPU k 只常驻第 k 份。' },
  { title: 'forward 前：all-gather 参数', caption: '每卡把自己的分片发给其他卡，拼出完整的 W；每卡收发约 3/4 层参数。FSDP 在算上一层时就预取这一层，让通信和计算重叠。' },
  { title: 'forward 算完：释放别人的分片', caption: 'torch 2.12.0 和 2.15.0 里 reshard_after_forward=True：算完立刻释放，只留自己那份。设为 False 就一直留到 backward、省掉下一次 all-gather，行为接近 SHARD_GRAD_OP（ZeRO-2）。' },
  { title: 'backward 前：再 all-gather 一次', caption: '反向要用完整的 W 求输入的梯度，所以再拼一次。这一次就是 ZeRO-3 比 DDP 多出来的那 Ψ 通信。' },
  { title: 'backward：算出本地梯度', caption: '每卡用自己那份数据算出完整的 ∇W，各卡的 ∇W 互不相同；算完就释放别人的参数分片。' },
  { title: 'reduce-scatter 梯度', caption: 'GPU k 收到所有卡第 k 份梯度之和（除以卡数就是平均），完整的本地梯度随即释放。DDP 的 all-reduce = reduce-scatter + all-gather，这里只做前一半。' },
  { title: '优化器只更新本卡分片', caption: '每卡用自己的梯度分片和优化器状态分片，只更新自己那 1/4 参数。不需要再 all-gather，下一次 forward 前自然会拼。（实际在整个 backward 结束后，对所有层的分片一起做）' },
];

if (FSDP_STEPS.length !== FSDP_STEP_COUNT) throw new Error('FSDP_STEPS must match FSDP_STEP_COUNT');

function Row({ cells, y, kind }: { cells: CellState[]; y: number; kind: 'param' | 'grad' }) {
  const x0 = FS.X0;
  return (
    <>
      {cells.map((c, j) => {
        const w = FS.COL / cells.length;
        return (
          <Block
            key={`${kind}${j}`}
            x={x0 + j * w}
            y={y}
            w={w}
            h={FS.CH}
            tone={c === 'new' ? 'accent' : 'muted'}
            dashed={c === 'absent'}
            className={`fsdp__cell fsdp__cell--${c}`}
          />
        );
      })}
    </>
  );
}

/** FSDP 一层在第 step 步时各卡的状态：上行参数分片 W，下行梯度分片 ∇W，色条是这一步做什么 */
export function FsdpStepFigure({ step }: { step: number }) {
  const f = fsdpFrame(step, GPUS);
  const hl = f.collective === 'all-gather' ? 'ag' : f.collective === 'reduce-scatter' ? 'rs' : undefined;
  return (
    <div className="fsdp">
      <Board width={FS.W} height={FS.H} label={`FSDP 第 ${step + 1} 步：${f.band}`}>
        <text className="fsdp__row" x={4} y={FS.PY + FS.CH / 2} dominantBaseline="central">
          W
        </text>
        <text className="fsdp__row" x={4} y={FS.GY + FS.CH / 2} dominantBaseline="central">
          ∇W
        </text>
        {Array.from({ length: GPUS }, (_, g) => (
          <g key={g} transform={`translate(${g * FS.STEP} 0)`} data-gpu={g}>
            <text className="fsdp__gpu" x={FS.X0 + FS.COL / 2} y={11} textAnchor="middle">
              GPU{g}
            </text>
            <Row cells={f.param[g]} y={FS.PY} kind="param" />
            <Row cells={f.grad[g]} y={FS.GY} kind="grad" />
          </g>
        ))}
        <Block
          x={FS.X0}
          y={FS.BY}
          w={FS.STEP * (GPUS - 1) + FS.COL}
          h={FS.BH}
          tone={f.collective ? 'accent' : 'muted'}
          hl={hl}
          label={f.band}
          className="fsdp__band"
        />
        <text className="fsdp__held" x={FS.X0 + (FS.STEP * (GPUS - 1) + FS.COL) / 2} y={FS.TY} textAnchor="middle">
          每卡持有：W {heldCount(f.param[0])}/{GPUS} · ∇W {heldCount(f.grad[0])}/{GPUS}
        </text>
      </Board>
    </div>
  );
}

/** zero-fsdp 页「图示」的分步动画：FSDP（ZeRO-3）一层的 all-gather / reduce-scatter 过程 */
export default function FsdpStepper() {
  return (
    <Stepper label="FSDP（ZeRO-3）一层的通信过程：4 张卡的参数分片和梯度分片" steps={FSDP_STEPS}>
      {(step) => <FsdpStepFigure step={step} />}
    </Stepper>
  );
}
