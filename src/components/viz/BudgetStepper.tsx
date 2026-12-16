import { ANSWER_PREFIX, BF, BF_H, BUDGET_STEP_COUNT, CAP, END, FLOOR, laneY, lanes, showReadout, tokenBoxes, visibleTokens, WAIT } from '../../lib/budget-forcing';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 5 步的标题和说明：机制照 s1（2501.19393） */
export const BUDGET_STEPS: StepDef[] = [
  {
    title: '① 不加预算：模型自己决定想多久',
    caption: `玩具模型想 8 个 token 以后写出思考结束标记 ${END}，接着作答。s1 的 budget forcing 不改权重，只在解码时盯着思考的长度：太长就截断，太短就不让它结束。`,
  },
  {
    title: `② 到上限就截断：接上 ${END} 和「${ANSWER_PREFIX}」`,
    caption: `上限是 ${CAP} 个 token。写满 ${CAP} 个时模型还没想完，解码循环直接接上思考结束标记，再接上「${ANSWER_PREFIX}」（s1 说这一句是可选的），让模型提前结束思考、给出当前最好的答案。`,
  },
  {
    title: `③ 想提前结束：屏蔽 ${END}，接上「${WAIT}」`,
    caption: `下限是 ${FLOOR} 个 token。模型写了 8 个 token 就想结束，这时还不够下限：解码循环不让 ${END} 出来，改为接上「${WAIT}」（s1 说也是可选的），鼓励模型回头检查刚才的推理。`,
  },
  {
    title: '④ 继续生成，直到过了下限',
    caption: `「${WAIT}」之后玩具模型又想了 3 个 token，还是不够 ${FLOOR} 个，再屏蔽一次、再接一个「${WAIT}」；之后想了 2 个 token，过了下限，这次 ${END} 放行。s1 说太频繁地屏蔽结束标记，可能让模型陷入重复的循环，而不是接着推理。`,
  },
  {
    title: '⑤ 读数：思考了多少 token，追加了几次',
    caption: `同一个模型、同一道题：不加预算想 8 个 token；上限 ${CAP} 时被截断在 ${CAP} 个；下限 ${FLOOR} 时追加了 2 次「${WAIT}」，一共写了 15 个（「${WAIT}」也算在思考里）。上限只截断，下限只延长，两者可以一起设。`,
  },
];

if (BUDGET_STEPS.length !== BUDGET_STEP_COUNT) throw new Error('BUDGET_STEPS must match BUDGET_STEP_COUNT');

const SHORT: Record<string, string> = { [END]: END, [WAIT]: WAIT, [ANSWER_PREFIX]: ANSWER_PREFIX };

/** 第 step 步：三条 token 序列（画到这一步为止），上限和下限的竖线，最后一步出读数 */
export function BudgetFigure({ step }: { step: number }) {
  if (!(Number.isInteger(step) && step >= 0 && step < BUDGET_STEP_COUNT)) throw new Error(`step ${step} out of range`);
  const all = lanes();
  return (
    <div className="bfs" data-step={step}>
      <Board width={BF.W} height={BF_H} label={`budget forcing 第 ${step + 1} 步：${BUDGET_STEPS[step].title}`}>
        {all.map((lane, li) => {
          const tokens = [...lane.result.thinking, ...lane.result.tail];
          const boxes = tokenBoxes(tokens);
          const n = visibleTokens(step, li);
          const y = laneY(li);
          const forced = lane.result.tail.length === 2;
          const mark = li === 1 ? CAP : li === 2 ? FLOOR : null;
          const mx = mark === null ? null : boxes[mark - 1].x + boxes[mark - 1].w + BF.GAP / 2;
          return (
            <g key={lane.id} className={n === 0 ? 'bfs__lane bfs__lane--todo' : 'bfs__lane'} data-lane={lane.id}>
              <text className="bfs__name" x={0} y={y + BF.CELL_H / 2} dominantBaseline="central">
                {lane.label}
              </text>
              {tokens.slice(0, n).map((t, i) => {
                const { x, w } = boxes[i];
                const tail = i >= lane.result.thinking.length;
                const hl = t === WAIT ? 'wait' : tail && forced ? 'cap' : undefined;
                const cls = t === WAIT ? 'bfs__tok bfs__tok--wait' : tail ? (forced ? 'bfs__tok bfs__tok--forced' : 'bfs__tok bfs__tok--end') : 'bfs__tok';
                return (
                  <g key={i} className={cls} data-hl={hl}>
                    <rect x={x} y={y} width={w} height={BF.CELL_H} rx={2} />
                    {SHORT[t] && (
                      <text x={x + w / 2} y={y + BF.CELL_H / 2} textAnchor="middle" dominantBaseline="central">
                        {SHORT[t]}
                      </text>
                    )}
                  </g>
                );
              })}
              {mx !== null && n > 0 && (
                <g className="bfs__mark">
                  <line x1={mx} y1={y - 5} x2={mx} y2={y + BF.CELL_H + 3} />
                  <text x={mx} y={y - 8} textAnchor="middle">
                    {li === 1 ? `上限 ${CAP}` : `下限 ${FLOOR}`}
                  </text>
                </g>
              )}
            </g>
          );
        })}
      </Board>
      {showReadout(step) && (
        <div className="bfs__read mono">
          {all.map((lane) => (
            <p key={lane.id} className="bfs__row" data-lane={lane.id} data-hl={lane.id === 'cap' ? 'cap' : lane.id === 'floor' ? 'wait' : undefined}>
              {`${lane.label}：思考 `}
              <b data-v="len">{String(lane.result.thinking.length)}</b>
              {' 个 token，追加 '}
              <b data-v="waits">{String(lane.result.waits)}</b>
              {` 次「${WAIT}」，${lane.result.tail.length === 2 ? '被截断' : '自己结束'}`}
            </p>
          ))}
        </div>
      )}
    </div>
  );
}

/** thinking-budget 页「图示」的分步动画：同一个玩具模型在不加预算、上限、下限三种情况下的解码 */
export default function BudgetStepper() {
  return (
    <Stepper label="budget forcing：到上限就接上思考结束标记和作答前缀，没到下限时屏蔽结束标记、接上 Wait；三种情况的思考长度和追加次数" steps={BUDGET_STEPS}>
      {(step) => <BudgetFigure step={step} />}
    </Stepper>
  );
}
