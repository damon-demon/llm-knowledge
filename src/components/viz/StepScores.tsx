import {
  aggregate,
  AGG_Y,
  firstError,
  hardLabels,
  MC_N,
  MC_SUCCESS,
  ORM_SCORE,
  PRM_SCORES,
  STEP_COUNT,
  stepY,
  STS,
  STS_H,
  WRONG_STEP,
} from '../../lib/step-scores';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: 'orm' | 'prm';
}

const f2 = (x: number) => x.toFixed(2);

/**
 * prm-orm 页 Compare 面板（静态）：同一条 5 步的解答，第 3 步算错。
 * ORM：右边一个括号，整条解答一个分。PRM：每一步一根分数条，右边两列是训练标签（8 次续写里成功几次、由此得到的硬标签）。
 * 联动 key：PRM 的续写次数一列（mc）和代码里的软标签一行；PRM 的 min 聚合框（agg）和代码里取 min 的一行。
 */
export default function StepScores({ kind }: Props) {
  const steps = Array.from({ length: STEP_COUNT }, (_, i) => i);
  const hard = hardLabels(MC_SUCCESS);
  const top = stepY(0);
  const bottom = stepY(STEP_COUNT - 1) + STS.ROW_H;
  const minScore = aggregate(PRM_SCORES, 'min');
  const err = firstError(PRM_SCORES);
  const label =
    kind === 'orm'
      ? `ORM：5 步的解答，第 ${WRONG_STEP + 1} 步算错，整条解答只得到一个分 ${f2(ORM_SCORE)}`
      : `PRM：每一步一个分 ${PRM_SCORES.map(f2).join('、')}，取 min 得 ${f2(minScore)}；8 次续写成功 ${MC_SUCCESS.join('、')} 次`;
  return (
    <div className="sts" data-sts={kind}>
      <Board width={STS.W} height={STS_H} label={label} framed={false}>
        {kind === 'prm' && (
          <g className="sts__head">
            <text x={STS.BAR_X} y={top - 6}>
              PRM 分
            </text>
            <text x={STS.MC_X} y={top - 6} textAnchor="middle">
              {`${MC_N} 次续写`}
            </text>
            <text x={STS.HARD_X} y={top - 6} textAnchor="middle">
              硬标签
            </text>
          </g>
        )}
        {steps.map((i) => {
          const y = stepY(i);
          const cy = y + STS.ROW_H / 2;
          const wrong = i === WRONG_STEP;
          return (
            <g key={i} className={wrong ? 'sts__row sts__row--wrong' : 'sts__row'} data-step={i + 1}>
              <Block x={0} y={y} w={STS.STEP_W} h={STS.ROW_H} label={wrong ? `步骤 ${i + 1} ✗` : `步骤 ${i + 1}`} className="sts__step" />
              {kind === 'prm' && (
                <>
                  <rect className="sts__track" x={STS.BAR_X} y={y + 6} width={STS.BAR_W} height={STS.ROW_H - 12} rx={2} />
                  <rect className="sts__bar" x={STS.BAR_X} y={y + 6} width={STS.BAR_W * PRM_SCORES[i]} height={STS.ROW_H - 12} rx={2} />
                  <text className="sts__score" x={STS.SCORE_X} y={cy} dominantBaseline="central">
                    {f2(PRM_SCORES[i])}
                  </text>
                  <text className="sts__mc" data-hl="mc" x={STS.MC_X} y={cy} textAnchor="middle" dominantBaseline="central">
                    {`${MC_SUCCESS[i]}/${MC_N}`}
                  </text>
                  <text
                    className={wrong && hard[i] === 1 ? 'sts__hard sts__hard--bad' : 'sts__hard'}
                    x={STS.HARD_X}
                    y={cy}
                    textAnchor="middle"
                    dominantBaseline="central"
                  >
                    {hard[i] === 1 ? '✓' : '✗'}
                  </text>
                </>
              )}
            </g>
          );
        })}
        {kind === 'orm' && (
          <g className="sts__orm">
            <path className="sts__brace" d={`M ${STS.BAR_X} ${top} h 8 V ${bottom} h -8`} />
            <Block
              x={STS.BAR_X + 20}
              y={(top + bottom) / 2 - STS.ROW_H / 2}
              w={STS.W - STS.BAR_X - 20}
              h={STS.ROW_H}
              tone="accent"
              label={`整条解答一个分：${f2(ORM_SCORE)}`}
              className="sts__whole"
            />
          </g>
        )}
        {kind === 'prm' ? (
          <>
            <Block x={0} y={AGG_Y} w={STS.W} h={STS.ROW_H} tone="accent" hl="agg" label={`取 min：${f2(minScore)}，判为错`} className="sts__agg" />
            <text className="sts__note" x={STS.W / 2} y={AGG_Y + STS.ROW_H + STS.NOTE_H / 2 + 2} textAnchor="middle" dominantBaseline="central">
              {`第一个低于 0.5 的是步骤 ${err + 1}`}
            </text>
          </>
        ) : (
          <>
            <Block x={0} y={AGG_Y} w={STS.W} h={STS.ROW_H} tone="muted" label={`${f2(ORM_SCORE)}：判为错`} className="sts__agg" />
            <text className="sts__note" x={STS.W / 2} y={AGG_Y + STS.ROW_H + STS.NOTE_H / 2 + 2} textAnchor="middle" dominantBaseline="central">
              不知道错在哪一步
            </text>
          </>
        )}
      </Board>
    </div>
  );
}
