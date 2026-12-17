import { DL, DLM_BLOCK, DLM_L, DLM_PROMPT, DLM_STEP_COUNT, dlX, dlY, frameAt, type DlmCell } from '../../lib/remask';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 5 步的标题和说明：机制照 2406.07524、2502.09992（低置信度重遮）、2503.09573（block diffusion） */
export const DLM_STEP_DEFS: StepDef[] = [
  {
    title: '① 回答的 8 个位置全是 [MASK]',
    caption: '生成前先放一段全是 [MASK] 的回答（图里写成 [M]，长 8 个 token），提示「周末做什么？」放在前面不动。回答长度和去噪轮数都是事先定好的超参数。LLaDA（2502.09992）的模型是不带因果 mask 的 Transformer，每个位置都看得到整段序列。',
  },
  {
    title: '② 第 1 轮：一次前向，同时预测所有被遮住的位置',
    caption: '每个 [MASK] 都得到一个预测（取概率最大的 token）和它的置信度（这个 token 的概率）。训练时随机遮住一部分 token、只在遮住的位置算交叉熵（2406.07524），学的正是这件事。结尾的「。」最有把握（0.90）；位置 2 猜成了「今」，把握很低（0.35）。',
  },
  {
    title: '③ 留下置信度最高的 2 个，其余重新遮住',
    caption: 'LLaDA 的低置信度重遮（low-confidence remasking）：这一轮按计划揭开 8 / 4 = 2 个，就留下置信度最高的「我」和「。」，其余 6 个位置的预测丢掉、重新变回 [MASK]，「今」也在其中。揭开的 token 以后不再改。',
  },
  {
    title: '④ 重复 4 轮，全部揭开',
    caption: '每一轮都对剩下的 [MASK] 重新预测，再留下最有把握的 2 个：第 2 轮有了「我」「。」作上下文，「们」「园」最有把握；位置 2 从第 2 轮起预测成了「明」，第 4 轮才揭开。4 轮一共 4 次前向，每次都要算全部 8 个位置：attention 是双向的，回答里每揭开一个 token，这个位置自己的 K、V 从第 1 层起、其余所有位置（连同提示）从第 2 层起都会跟着变，不能像自回归那样缓存。揭开的顺序也不是从左到右。',
  },
  {
    title: '⑤ block diffusion：块和块之间从左到右，块内去噪',
    caption: 'block diffusion（2503.09573）把回答切成块（这里块长 4），块和块之间用块级因果的 attention。块 1 去噪 2 轮、全部揭开以后固定下来，它的 KV 可以缓存；块 2 只看提示、块 1 和自己，同样去噪 2 轮。块长取 1 时每块只有一个 token，生成就是一次一个 token 的自回归。',
  },
];

if (DLM_STEP_DEFS.length !== DLM_STEP_COUNT) throw new Error('DLM_STEP_DEFS must match DLM_STEP_COUNT');

/** 揭开的新 token 联动 keep，预测的一整行联动 pred */
const CELL_CLASS: Record<DlmCell, string> = {
  mask: 'dlx__cell dlx__cell--mask',
  pred: 'dlx__cell dlx__cell--pred',
  top: 'dlx__cell dlx__cell--pred dlx__cell--top',
  wrong: 'dlx__cell dlx__cell--pred dlx__cell--wrong',
  new: 'dlx__cell dlx__cell--new',
  done: 'dlx__cell dlx__cell--done',
  none: 'dlx__cell dlx__cell--none',
};

const BLOCK_LABELS = ['块 1（KV 缓存）', '块 2'];

/** 第 step 步：上面是提示和位置编号（第 ⑤ 步换成两个块的括号），下面一行一行是回答的样子 */
export function RemaskFigure({ step }: { step: number }) {
  const f = frameAt(step);
  return (
    <div className="dlx" data-step={step}>
      <Board width={DL.W} height={DL.H} label={`masked diffusion 生成第 ${step + 1} 步：${DLM_STEP_DEFS[step].title}`}>
        <text className="dlx__prompt" x={DL.X0} y={DL.PROMPT_Y}>
          {`提示：${DLM_PROMPT}`}
        </text>
        {f.block ? (
          <g className="dlx__blocks" data-hl="block">
            {BLOCK_LABELS.map((label, b) => {
              const x0 = dlX(b * DLM_BLOCK);
              const x1 = dlX((b + 1) * DLM_BLOCK - 1) + DL.CW;
              return (
                <g key={b} className="dlx__blk">
                  <path d={`M${x0} ${DL.IDX_Y + 5} V${DL.IDX_Y + 2} H${x1} V${DL.IDX_Y + 5}`} />
                  <text x={(x0 + x1) / 2} y={DL.IDX_Y - 2} textAnchor="middle">
                    {label}
                  </text>
                </g>
              );
            })}
          </g>
        ) : (
          <g className="dlx__idx">
            {Array.from({ length: DLM_L }, (_, p) => (
              <text key={p} x={dlX(p) + DL.CW / 2} y={DL.IDX_Y} textAnchor="middle">
                {String(p)}
              </text>
            ))}
          </g>
        )}
        {f.rows.map((row, r) => {
          const isPred = row.cells.some((c) => c.conf !== undefined);
          const fresh = row.cells.filter((c) => c.kind === 'new');
          const rest = row.cells.filter((c) => c.kind !== 'new');
          const cell = (c: (typeof row.cells)[number]) => (
            <g key={c.p} className={CELL_CLASS[c.kind]} data-p={c.p}>
              <rect x={dlX(c.p)} y={dlY(r)} width={DL.CW} height={DL.CH} rx={3} />
              {c.text && (
                <text x={dlX(c.p) + DL.CW / 2} y={dlY(r) + DL.CH / 2} textAnchor="middle" dominantBaseline="central">
                  {c.text}
                </text>
              )}
              {c.conf !== undefined && (
                <text className="dlx__conf" x={dlX(c.p) + DL.CW / 2} y={dlY(r) + DL.CH + 9} textAnchor="middle">
                  {c.conf.toFixed(2)}
                </text>
              )}
            </g>
          );
          return (
            <g key={r} className={isPred ? 'dlx__state dlx__state--pred' : 'dlx__state'} data-hl={isPred ? 'pred' : undefined}>
              <text className="dlx__label" x={DL.X0 - 6} y={dlY(r) + DL.CH / 2} textAnchor="end" dominantBaseline="central">
                {row.label}
              </text>
              {rest.map(cell)}
              {fresh.length > 0 && (
                <g className="dlx__new" data-hl="keep">
                  {fresh.map(cell)}
                </g>
              )}
            </g>
          );
        })}
      </Board>
      <div className="dlx__read mono">
        <p className="dlx__row" data-hl="keep">
          {'已揭开 '}
          <b data-v="done">{`${f.done} / ${DLM_L}`}</b>
          {' 个 token'}
        </p>
        <p className="dlx__row" data-hl={f.calls > 0 ? 'pred' : undefined}>
          {'前向 '}
          <b data-v="calls">{String(f.calls)}</b>
          {' 次，每次算 '}
          <b data-v="width">{String(f.width)}</b>
          {' 个回答位置'}
        </p>
        {f.block && (
          <p className="dlx__row" data-hl="block">
            {'块 1 揭开以后固定，KV 缓存起来；块 2 每次只看提示、块 1 和块 2'}
          </p>
        )}
      </div>
      <p className="dlx__note">示意：置信度是一张固定的表，玩具模型按回答里已经揭开了几个 token 查表；每一轮揭开几个按 8 个位置、4 轮平均分。</p>
    </div>
  );
}

/** diffusion-lm 页「图示」的分步动画：全 [MASK] → 同时预测 → 留下最有把握的、其余重遮 → 4 轮揭开 → block diffusion */
export default function RemaskStepper() {
  return (
    <Stepper label="masked diffusion 语言模型怎样生成：8 个 [MASK] 的回答，每一轮同时预测、留下置信度最高的 2 个、其余重新遮住，4 轮全部揭开；最后换成块长 4 的 block diffusion" steps={DLM_STEP_DEFS}>
      {(step) => <RemaskFigure step={step} />}
    </Stepper>
  );
}
