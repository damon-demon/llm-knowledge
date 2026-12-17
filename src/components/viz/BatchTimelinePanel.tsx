import { CB, CB_BUDGET, CB_TICKS, cbRun, cbX, cbY, fmtMs, maxGap, maxGapAt, prefillSpans, ttft, type CbPolicy } from '../../lib/continuous-batching';
import { Board } from './primitives/Board';

interface Props {
  kind: CbPolicy;
}

const LABEL: Record<CbPolicy, string> = {
  static: '静态 batch：A、B、C 一起 prefill、一起 decode，先做完的 B、A 占着位置等 C 做完；8 毫秒到达的 D 一直排队，整批结束以后才开始',
  iteration: '迭代级调度：B 做完的下一步 D 就加入，它 256 个 token 的整段 prompt 和 A、C 的 decode 放在同一步，A、C 这两个 token 之间隔得最长',
  chunked: `chunked prefill：每一步先放 decode，再用 prefill 块把 ${CB_BUDGET} 个 token 的预算填满，D 的 prompt 分三步做完，A、C 的间隔不再被整段 prefill 拉长`,
};

/**
 * continuous-batching 页 Compare 面板（静态）：4 行是 4 个请求，横轴是时间（0 到 56 毫秒）。
 * 主色的块是 prefill（chunked 里一块是一步的那一份），点是输出的 token，虚线是排队，表面色的虚线框是做完了还占着位置（只在 static 里）；
 * 每个请求最长的那段间隔在下面画一条警示色的线。
 * 联动 key：join（排队的虚线、TTFT 那一列读数 ↔ 维度表「新请求何时加入」↔ simulate 里收进新请求的一行）；
 * chunk（prefill 的块 ↔「prefill 怎么放」↔ 算这一步放多少 prefill 的一行）；gap（最长间隔的线、最大间隔那一列读数 ↔「token 间隔」↔ max_gap 的 return）。
 */
export default function BatchTimelinePanel({ kind }: Props) {
  const { reqs, steps } = cbRun(kind);
  const last = steps[steps.length - 1].end;
  const mid = (i: number) => cbY(i) + CB.BAR / 2;
  return (
    <div className="cbt" data-cbt={kind}>
      <Board width={CB.W} height={CB.H} label={LABEL[kind]} framed={false}>
        <g className="cbt__steps">
          {steps.map((s, k) => (
            <line key={k} x1={cbX(s.end)} x2={cbX(s.end)} y1={CB.Y0 - 3} y2={CB.AXIS_Y} />
          ))}
        </g>
        {reqs.map((r, i) => (
          <text key={r.name} className="cbt__name" x={CB.X0 - 5} y={mid(i) + 3} textAnchor="end">
            {r.name}
          </text>
        ))}
        {reqs.map((r, i) =>
          r.admit > r.arrival ? (
            <g key={r.name} className="cbt__wait" data-hl="join">
              <line className="cbt__hit" x1={cbX(r.arrival)} x2={cbX(r.admit)} y1={mid(i)} y2={mid(i)} />
              <line className="cbt__dash" x1={cbX(r.arrival)} x2={cbX(r.admit)} y1={mid(i)} y2={mid(i)} />
            </g>
          ) : null,
        )}
        {reqs.map((r, i) =>
          r.release - r.out[r.out.length - 1] > 1e-9 ? (
            <rect key={r.name} className="cbt__held" x={cbX(r.out[r.out.length - 1])} y={cbY(i)} width={cbX(r.release) - cbX(r.out[r.out.length - 1])} height={CB.BAR} rx={1.5} />
          ) : null,
        )}
        <g className="cbt__pre" data-hl="chunk">
          {reqs.flatMap((r, i) =>
            prefillSpans(kind, r.name).map(([a, b, n]) => (
              <rect key={`${r.name}-${a}`} data-req={r.name} data-n={n} x={cbX(a) + 0.4} y={cbY(i)} width={cbX(b) - cbX(a) - 0.8} height={CB.BAR} rx={1.5} />
            )),
          )}
        </g>
        <g className="cbt__toks">
          {reqs.flatMap((r, i) => r.out.map((t, k) => <circle key={`${r.name}-${k}`} data-req={r.name} cx={cbX(t)} cy={mid(i)} r={1.7} />))}
        </g>
        {reqs.map((r, i) => {
          const k = maxGapAt(r);
          const y = cbY(i) + CB.BAR + 4;
          return (
            <g key={r.name} className="cbt__gap" data-hl="gap" data-req={r.name}>
              <line className="cbt__hit" x1={cbX(r.out[k])} x2={cbX(r.out[k + 1])} y1={y} y2={y} />
              <line className="cbt__gapline" x1={cbX(r.out[k])} x2={cbX(r.out[k + 1])} y1={y} y2={y} />
            </g>
          );
        })}
        <g className="cbt__axis">
          <line x1={CB.X0} x2={CB.X1} y1={CB.AXIS_Y} y2={CB.AXIS_Y} />
          {CB_TICKS.map((t) => (
            <g key={t}>
              <line x1={cbX(t)} x2={cbX(t)} y1={CB.AXIS_Y} y2={CB.AXIS_Y + 3} />
              <text x={cbX(t)} y={CB.AXIS_Y + 12} textAnchor="middle">
                {String(t)}
              </text>
            </g>
          ))}
          <text x={CB.W - 2} y={CB.AXIS_Y + 12} textAnchor="end">
            毫秒
          </text>
        </g>
      </Board>
      <div className="cbt__read mono">
        <div className="cbt__grid">
          <span className="cbt__h">请求</span>
          <span className="cbt__h">TTFT</span>
          <span className="cbt__h">最大间隔</span>
          {reqs.map((r) => [
            <span key={`${r.name}-n`}>{r.name}</span>,
            <span key={`${r.name}-t`} className="cbt__cell" data-hl="join">
              <b data-v={`ttft-${r.name}`}>{fmtMs(ttft(r))}</b>
            </span>,
            <span key={`${r.name}-g`} className="cbt__cell" data-hl="gap">
              <b data-v={`gap-${r.name}`}>{fmtMs(maxGap(r))}</b>
            </span>,
          ])}
        </div>
        <p className="cbt__row">
          {'全部做完 '}
          <b data-v="end">{fmtMs(last)}</b>
          {` 毫秒，共 ${steps.length} 步`}
        </p>
      </div>
    </div>
  );
}
