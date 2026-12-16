import { answerRow, BUDGET, criticalPath, DEPTH, finishY, keptCol, REVISE_ROW, TT, TT_SPAN, ttH, ttNodes, ttX, ttY, verifierCalls, WIDTH, type TtsKind } from '../../lib/tts-panels';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: TtsKind;
}

const LABEL: Record<TtsKind, string> = {
  seq: `顺序：一条轨迹走 ${BUDGET} 步，第 ${REVISE_ROW + 1} 步起回头检查、修改，第 ${BUDGET} 步出答案，不用验证器`,
  par: `并行：${WIDTH} 条轨迹各走 ${DEPTH} 步，最后投票或用验证器挑一条，第 ${DEPTH} 步出答案`,
  search: `搜索：每一层 ${WIDTH} 个候选步骤，验证器打分后只保留最高的一个，共 ${DEPTH} 层，第 ${DEPTH} 步出答案，打分 ${BUDGET} 次`,
};

const fmtScore = (s: number) => s.toFixed(2).replace(/^0/, '').replace(/0$/, '');

/**
 * test-time-scaling 页 Compare 面板（静态）：纵向是时间，一行是一步。最上面是题目，最下面的虚线是出答案的时刻。
 * 联动 key：path（出答案的虚线、读数的第一行和维度表的「关键路径」一列）；verify（搜索时候选里的分、并行的聚合框、读数的第二行和「要不要验证器」一列）。
 */
export default function TtsPanel({ kind }: Props) {
  const nodes = ttNodes(kind);
  const cx = (col: number) => ttX(col) + TT.NODE_W / 2;
  const bottom = (row: number) => ttY(row) + TT.NODE_H;
  const aRow = answerRow(kind);
  const edges: { x1: number; y1: number; x2: number; y2: number }[] = [];
  const cols = kind === 'seq' ? [1] : [0, 1, 2];
  for (const c of cols) edges.push({ x1: TT.X0 + TT_SPAN / 2, y1: TT.Q_H, x2: cx(c), y2: ttY(0) });
  if (kind === 'seq') {
    for (let r = 1; r < BUDGET; r++) edges.push({ x1: cx(1), y1: bottom(r - 1), x2: cx(1), y2: ttY(r) });
  } else if (kind === 'par') {
    for (const c of cols) for (let r = 1; r < DEPTH; r++) edges.push({ x1: cx(c), y1: bottom(r - 1), x2: cx(c), y2: ttY(r) });
  } else {
    for (let r = 1; r < DEPTH; r++) for (const c of cols) edges.push({ x1: cx(keptCol(r - 1)), y1: bottom(r - 1), x2: cx(c), y2: ttY(r) });
  }
  const lastCols = kind === 'seq' ? [1] : kind === 'par' ? cols : [keptCol(DEPTH - 1)];
  for (const c of lastCols) edges.push({ x1: cx(c), y1: bottom(aRow - 1), x2: kind === 'par' ? cx(c) : TT.X0 + TT_SPAN / 2, y2: ttY(aRow) });
  const fy = finishY(kind);
  return (
    <div className="tts" data-tts={kind}>
      <Board width={TT.W} height={ttH(kind)} label={LABEL[kind]} framed={false}>
        <Block x={TT.X0} y={0} w={TT_SPAN} h={TT.Q_H} label="题目" className="tts__q" />
        {edges.map((e, i) => (
          <line key={i} className="tts__edge" x1={e.x1} y1={e.y1} x2={e.x2} y2={e.y2} />
        ))}
        {nodes.map((n) => {
          const kept = kind === 'search' && !n.pruned;
          const cls = kind !== 'search' ? 'tts__step' : kept ? 'tts__step tts__step--kept' : 'tts__step tts__step--pruned';
          return (
            <g key={`${n.row}-${n.col}`} className={kept ? 'tts__node tts__node--kept' : 'tts__node'}>
              <Block x={ttX(n.col)} y={ttY(n.row)} w={TT.NODE_W} h={TT.NODE_H} tone={kept ? 'accent' : 'muted'} dashed={n.pruned} className={cls} />
              {n.score !== undefined && (
                <text className="tts__score" data-hl="verify" x={cx(n.col)} y={ttY(n.row) + TT.NODE_H / 2} textAnchor="middle" dominantBaseline="central">
                  {fmtScore(n.score)}
                </text>
              )}
            </g>
          );
        })}
        {kind === 'seq' && (
          <text className="tts__note" x={ttX(1) + TT.NODE_W + 6} y={ttY(REVISE_ROW) + TT.NODE_H / 2} dominantBaseline="central">
            回头修改
          </text>
        )}
        {kind === 'par' ? (
          <Block x={TT.X0} y={ttY(aRow)} w={TT_SPAN} h={TT.NODE_H + 2} tone="accent" hl="verify" label="投票或挑一条" className="tts__agg" />
        ) : (
          <Block x={TT.X0} y={ttY(aRow)} w={TT_SPAN} h={TT.NODE_H + 2} label="答案" className="tts__ans" />
        )}
        <g className="tts__finish" data-hl="path">
          <line className="tts__finishline" x1={0} y1={fy} x2={TT.W} y2={fy} />
          <text className="tts__finishlabel" x={TT.W / 2} y={fy + 9} textAnchor="middle">
            {`第 ${criticalPath(kind)} 步出答案`}
          </text>
        </g>
      </Board>
      <div className="tts__read mono">
        <p className="tts__row" data-hl="path">
          {'关键路径：'}
          <b data-v="path">{String(criticalPath(kind))}</b>
          {kind === 'seq' ? ' 步' : kind === 'par' ? ' 步，再聚合一次' : ' 步，每层等一次打分'}
        </p>
        <p className="tts__row" data-hl="verify">
          {'验证器打分：'}
          <b data-v="verify">{String(verifierCalls(kind))}</b>
          {kind === 'par' ? ' 次（Best-of-N；投票时 0 次）' : ' 次'}
        </p>
      </div>
    </div>
  );
}
