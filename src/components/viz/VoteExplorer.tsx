import { nPath, passAtN, voteAccuracy, voteLimit, VT, VT_INIT, VT_N, vtFmt, vtX, vtY } from '../../lib/vote-accuracy';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const X_TICKS = [1, 10, 20, 30, 40];
const Y_TICKS = [0, 0.25, 0.5, 0.75, 1];

interface Props {
  p: number;
  q: number;
  n: number;
}

function limitText(p: number, q: number): string {
  const l = voteLimit(p, q);
  if (l === 1) return '（p > q，正确答案是众数）';
  if (l === 0) return '（p < q，错误答案是众数）';
  return '（p = q，两个答案一样多）';
}

/**
 * 横轴是采样数 N，纵轴是准确率。主色实线是 N 次采样多数投票的准确率，虚线是只采 1 条（pass@1 = p），点线是 N 条里至少一条对（pass@N）；
 * 竖线和圆点标出当前的 N。最下面一行是图例。
 * 联动 key：vote（投票曲线、它上面的点、读数的一行 ↔ self_consistency.py 里 vote_accuracy 累加的一行）；
 * cover（pass@N 曲线、它上面的点、读数的一行 ↔ pass_at_n 的 return 一行）。
 */
export function VoteCurves({ p, q, n }: Props) {
  const vote = voteAccuracy(p, q, n);
  const cover = passAtN(p, n);
  const lim = voteLimit(p, q);
  const x = vtX(n);
  return (
    <div className="vtx" data-p={p.toFixed(2)} data-q={q.toFixed(2)}>
      <Board width={VT.W} height={VT.H} label={`p = ${p.toFixed(2)}，q = ${q.toFixed(2)}，N = ${n}：多数投票的准确率 ${vtFmt(vote)}，只采 1 条 ${vtFmt(p)}，N 条里至少一条对 ${vtFmt(cover)}`}>
        {Y_TICKS.map((t) => (
          <g key={`y${t}`}>
            <line className="vtx__grid" x1={VT.X0} y1={vtY(t)} x2={VT.X1} y2={vtY(t)} />
            <text className="vtx__tick" x={VT.X0 - 4} y={vtY(t) + 3} textAnchor="end">
              {String(t)}
            </text>
          </g>
        ))}
        {X_TICKS.map((t) => (
          <text key={`x${t}`} className="vtx__tick" x={vtX(t)} y={VT.Y0 + 12} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <line className="vtx__axis" x1={VT.X0} y1={VT.Y0} x2={VT.X1} y2={VT.Y0} />
        <line className="vtx__axis" x1={VT.X0} y1={VT.Y0} x2={VT.X0} y2={VT.Y1} />
        <text className="vtx__tick" x={VT.X1} y={VT.Y0 + 24} textAnchor="end">
          采样数 N
        </text>
        <line className="vtx__now" x1={x} y1={VT.Y0} x2={x} y2={VT.Y1} />
        <line className="vtx__pass1" x1={VT.X0} y1={vtY(p)} x2={VT.X1} y2={vtY(p)} />
        <g className="vtx__cover" data-hl="cover">
          <path className="vtx__curve" d={nPath((k) => passAtN(p, k))} />
          <circle className="vtx__dot" cx={x} cy={vtY(cover)} r={3} />
        </g>
        <g className="vtx__vote" data-hl="vote">
          <path className="vtx__curve" d={nPath((k) => voteAccuracy(p, q, k))} />
          <circle className="vtx__dot" cx={x} cy={vtY(vote)} r={3.5} />
        </g>
        <g className="vtx__legend">
          <line className="vtx__key vtx__key--vote" x1={VT.X0} y1={VT.LEGEND_Y} x2={VT.X0 + 18} y2={VT.LEGEND_Y} />
          <text x={VT.X0 + 22} y={VT.LEGEND_Y + 3}>
            多数投票
          </text>
          <line className="vtx__key vtx__key--cover" x1={VT.X0 + 100} y1={VT.LEGEND_Y} x2={VT.X0 + 118} y2={VT.LEGEND_Y} />
          <text x={VT.X0 + 122} y={VT.LEGEND_Y + 3}>
            pass@N
          </text>
          <line className="vtx__key vtx__key--pass1" x1={VT.X0 + 190} y1={VT.LEGEND_Y} x2={VT.X0 + 208} y2={VT.LEGEND_Y} />
          <text x={VT.X0 + 212} y={VT.LEGEND_Y + 3}>
            pass@1
          </text>
        </g>
      </Board>
      <div className="vtx__read mono">
        <p className="vtx__row" data-vtx="vote" data-hl="vote">
          {`N = ${n} 次采样多数投票：`}
          <b data-v="vote">{vtFmt(vote)}</b>
        </p>
        <p data-vtx="pass1">
          {'只采 1 条（pass@1）：'}
          <b data-v="pass1">{vtFmt(p)}</b>
        </p>
        <p className="vtx__row" data-vtx="cover" data-hl="cover">
          {`${n} 条里至少一条对（pass@N）：`}
          <b data-v="cover">{vtFmt(cover)}</b>
        </p>
        <p data-vtx="limit">
          {'N → ∞ 时投票：'}
          <b data-v="limit">{String(lim)}</b>
          {limitText(p, q)}
        </p>
      </div>
    </div>
  );
}

/** 拖动正确答案的概率 p、最常见错误答案的概率 q 和采样数 N，看多数投票的准确率（self-consistency 页「图示」） */
export default function VoteExplorer() {
  const fmt = (v: number) => (v / 100).toFixed(2);
  return (
    <Explorable
      label="多数投票：拖动正确答案的概率 p、最常见错误答案的概率 q 和采样数 N，看投票的准确率随 N 怎么变"
      params={[
        { key: 'p', label: 'p（正确）', min: 5, max: 60, initial: Math.round(VT_INIT.p * 100), format: fmt },
        { key: 'q', label: 'q（错误）', min: 0, max: 40, initial: Math.round(VT_INIT.q * 100), format: fmt },
        { key: 'n', label: 'N', min: 1, max: VT_N, initial: VT_INIT.n },
      ]}
    >
      {({ p, q, n }) => (
        <>
          <VoteCurves p={p / 100} q={q / 100} n={n} />
          <p className="vtx__note">
            每次采样独立地以概率 p 得到正确答案、以概率 q 得到同一个错误答案，其余 1 − p − q 的概率各给一个只出现一次的答案；平票时随机挑一个。曲线和读数都是按这个模型精确算出的，不是模拟。示意：真实模型的错误答案不止一种，各次采样之间也不独立。
          </p>
        </>
      )}
    </Explorable>
  );
}
