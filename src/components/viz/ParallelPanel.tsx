import {
  CANDS,
  cellXY,
  criticalPath,
  FJ,
  fjMask,
  fjPositions,
  fjSegments,
  PAR,
  PAR_SPAN,
  parH,
  parX,
  parY,
  POS_Y,
  ROUNDS,
  roundRow,
  STEPS,
  synthRow,
  totalSteps,
  VOTE_ANSWERS,
  VOTE_LENS,
  VOTE_ROW,
  voteWinner,
  type ParKind,
} from '../../lib/parallel-panels';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';
import { Heatmap } from './primitives/Heatmap';

interface Props {
  kind: ParKind;
}

const win = voteWinner();
const LABEL: Record<ParKind, string> = {
  vote: `独立采样：3 条推理各走 ${VOTE_LENS.join('、')} 步，答案是 ${VOTE_ANSWERS.join('、')}，投票选出 ${win.answer}；关键路径 ${criticalPath('vote')} 步，共 ${totalSteps('vote')} 步`,
  forkjoin: `原生 fork–join：注意力 mask，前缀 ${FJ.prefix} 个 token，两个分支 ${FJ.branches.join('、')} 个互相看不见，汇总 ${FJ.join} 个读得到前面全部；位置编号 ${fjPositions().join(' ')}，关键路径 ${criticalPath('forkjoin')} 步，共 ${totalSteps('forkjoin')} 步`,
  rounds: `多轮汇总：${ROUNDS} 轮，每轮 ${CANDS} 个候选各走 ${STEPS} 步，再汇总一次；关键路径 ${criticalPath('rounds')} 步，共 ${totalSteps('rounds')} 步`,
};
const JOIN: Record<ParKind, string> = {
  vote: `投票，${win.answer} 得 ${win.votes} 票`,
  forkjoin: '汇总读全部分支',
  rounds: '每轮汇总全部候选',
};
const TOKEN = ['P', 'A', 'B', 'S'];

/**
 * parallel-thinking 页 Compare 面板（静态）。投票和多轮汇总纵向是时间、一行是一步；fork–join 画注意力 mask（行是 query，列是 key）。
 * 联动 key：path（关键路径上的步骤、fork–join 的位置编号、读数的第一行和维度表的「关键路径」一列）；
 * join（投票框、汇总框、fork–join 汇总的两行 mask、读数的第二行和「聚合方式」一列 ↔ parallel_thinking.py 里汇总看得见全部的一行）；
 * cut（fork–join 里分支 B 看不见分支 A 的那一块 ↔ 只看前缀和同一段的一行）。
 */
export default function ParallelPanel({ kind }: Props) {
  return (
    <div className="par" data-par={kind}>
      <Board width={PAR.W} height={parH(kind)} label={LABEL[kind]} framed={false}>
        {kind === 'vote' ? <VoteBody /> : kind === 'forkjoin' ? <ForkJoinBody /> : <RoundsBody />}
      </Board>
      <div className="par__read mono">
        <p className="par__row" data-hl="path">
          {'关键路径 '}
          <b data-v="path">{String(criticalPath(kind))}</b>
          {' 步，共 '}
          <b data-v="total">{String(totalSteps(kind))}</b>
          {' 步'}
        </p>
        <p className="par__row" data-hl="join">
          {'聚合：'}
          <b data-v="join">{JOIN[kind]}</b>
        </p>
      </div>
    </div>
  );
}

const cx = (col: number) => parX(col) + PAR.NODE_W / 2;
const bottom = (row: number) => parY(row) + PAR.NODE_H;

function Question() {
  return <Block x={PAR.X0} y={0} w={PAR_SPAN} h={PAR.Q_H} label="题目" className="par__q" />;
}

function VoteBody() {
  const longest = VOTE_LENS.indexOf(Math.max(...VOTE_LENS));
  return (
    <>
      <Question />
      {VOTE_LENS.map((n, c) => (
        <g key={c} className="par__chain">
          <line className="par__edge" x1={PAR.X0 + PAR_SPAN / 2} y1={PAR.Q_H} x2={cx(c)} y2={parY(0)} />
          {Array.from({ length: n }, (_, r) => (
            <g key={r}>
              {r > 0 && <line className="par__edge" x1={cx(c)} y1={bottom(r - 1)} x2={cx(c)} y2={parY(r)} />}
              <Block x={parX(c)} y={parY(r)} w={PAR.NODE_W} h={PAR.NODE_H} hl={c === longest ? 'path' : undefined} className="par__step" />
            </g>
          ))}
          <line className="par__edge" x1={cx(c)} y1={bottom(n - 1)} x2={cx(c)} y2={parY(n)} />
          <text className={VOTE_ANSWERS[c] === win.answer ? 'par__ans par__ans--win' : 'par__ans'} x={cx(c)} y={parY(n) + PAR.NODE_H / 2} textAnchor="middle" dominantBaseline="central">
            {VOTE_ANSWERS[c]}
          </text>
          <line className="par__edge" x1={cx(c)} y1={bottom(n)} x2={cx(c)} y2={parY(VOTE_ROW)} />
        </g>
      ))}
      <Block x={PAR.X0} y={parY(VOTE_ROW)} w={PAR_SPAN} h={PAR.NODE_H + 2} tone="accent" hl="join" label={`投票 → ${win.answer}`} className="par__agg" />
    </>
  );
}

function ForkJoinBody() {
  const seg = fjSegments();
  const mask = fjMask();
  const J = FJ.branches.length;
  const names = seg.map((s) => TOKEN[s + 1]);
  const vals = mask.map((row) => row.map((on) => (on ? 0.75 : null)));
  const firstJoin = seg.indexOf(J);
  const aCols = seg.flatMap((s, j) => (s === 0 ? [j] : []));
  const bRows = seg.flatMap((s, i) => (s === 1 ? [i] : []));
  const step = PAR.CELL + PAR.GAP;
  return (
    <>
      <Heatmap values={vals.slice(0, firstJoin)} x={PAR.MX} y={PAR.MY} cell={PAR.CELL} gap={PAR.GAP} tone="muted" rowLabels={names.slice(0, firstJoin)} colLabels={names} />
      <Heatmap values={vals.slice(firstJoin)} x={PAR.MX} y={PAR.MY + cellXY(firstJoin)} cell={PAR.CELL} gap={PAR.GAP} hl="join" rowLabels={names.slice(firstJoin)} />
      <rect
        className="par__cut"
        data-hl="cut"
        x={PAR.MX + cellXY(aCols[0]) - 1.5}
        y={PAR.MY + cellXY(bRows[0]) - 1.5}
        width={aCols.length * step - PAR.GAP + 3}
        height={bRows.length * step - PAR.GAP + 3}
        rx={2}
      />
      <g className="par__pos" data-hl="path">
        <text className="par__poslabel" x={PAR.MX - 4} y={POS_Y} textAnchor="end" dominantBaseline="central">
          位置
        </text>
        {fjPositions().map((p, j) => (
          <text key={j} className="par__posnum" x={PAR.MX + cellXY(j) + PAR.CELL / 2} y={POS_Y} textAnchor="middle" dominantBaseline="central">
            {String(p)}
          </text>
        ))}
      </g>
    </>
  );
}

function RoundsBody() {
  const longest = 1;
  return (
    <>
      <Question />
      {Array.from({ length: ROUNDS }, (_, r) => {
        const top = roundRow(r);
        const sy = parY(synthRow(r));
        const from = r === 0 ? PAR.Q_H : bottom(synthRow(r - 1)) + 2;
        const last = r === ROUNDS - 1;
        return (
          <g key={r} className="par__round">
            {Array.from({ length: CANDS }, (_, c) => (
              <g key={c}>
                <line className="par__edge" x1={PAR.X0 + PAR_SPAN / 2} y1={from} x2={cx(c)} y2={parY(top)} />
                {Array.from({ length: STEPS }, (_, s) => (
                  <g key={s}>
                    {s > 0 && <line className="par__edge" x1={cx(c)} y1={bottom(top + s - 1)} x2={cx(c)} y2={parY(top + s)} />}
                    <Block x={parX(c)} y={parY(top + s)} w={PAR.NODE_W} h={PAR.NODE_H} hl={c === longest ? 'path' : undefined} className="par__step" />
                  </g>
                ))}
                <line className="par__edge" x1={cx(c)} y1={bottom(top + STEPS - 1)} x2={cx(c)} y2={sy} />
              </g>
            ))}
            <Block x={PAR.X0} y={sy} w={PAR_SPAN} h={PAR.NODE_H + 2} tone="accent" hl="join" label={last ? '汇总 → 答案' : '汇总'} className="par__agg" />
          </g>
        );
      })}
    </>
  );
}
