import { fmtMs, maxGap, maxGapAt, ttft } from '../../lib/continuous-batching';
import { PD, PD_BUDGET, PD_TICKS, pdRun, pdX, pdY, type PdKind } from '../../lib/pd-disaggregation';
import { Board } from './primitives/Board';

interface Props {
  kind: PdKind;
}

const LABEL: Record<PdKind, string> = {
  colocated: `放在一起：A、C 在第 1 张卡上，B、D 在第 2 张卡上，每张卡既做 prefill 又做 decode，用 chunked prefill，每一步最多 ${PD_BUDGET} 个 token；C、D 的 prompt 分块做的那几步，同一张卡上 A、B 的 decode 也跟着变慢`,
  disagg: '分开：一张卡只做 prefill，一张卡只做 decode；prefill 卡做完一个请求的 prompt 就出第一个 token，把 KV 传给 decode 卡，decode 卡每一步只有 decode；10 毫秒到达的 D 要等 prefill 卡做完 C',
};

/**
 * pd-disaggregation 页 Compare 面板（静态）：4 行是 4 个请求，横轴是时间（0 到 48 毫秒）。
 * 主色的块是 prefill（放在一起时一块是一步的那一份），点是输出的 token，虚线是排队，警示色的横条是 KV 传输（只在分开时有）；
 * 每个请求最长的那段间隔在下面画一条警示色的线。
 * 联动 key：gap（最长间隔的线、最大间隔那一列读数 ↔ 维度表「decode 的间隔」）；transfer（KV 传输的横条 ↔「KV 传输」↔ kv_transfer_time 里整段传的 return）；
 * queue（排队的虚线、TTFT 那一列读数 ↔「负载」↔ prefill_ttft 的 return）。
 */
export default function PdTimelinePanel({ kind }: Props) {
  const { rows, end, busy } = pdRun(kind);
  const mid = (i: number) => pdY(i) + PD.BAR / 2;
  return (
    <div className="pdt" data-pdt={kind}>
      <Board width={PD.W} height={PD.H} label={LABEL[kind]} framed={false}>
        {rows.map((r, i) => (
          <g key={r.name}>
            <text className="pdt__name" x={r.gpu === null ? PD.X0 - 5 : PD.X0 - 19} y={mid(i) + 3} textAnchor="end">
              {r.name}
            </text>
            {r.gpu === null ? null : (
              <text className="pdt__gpu" x={PD.X0 - 3} y={mid(i) + 3} textAnchor="end">
                {`卡${r.gpu + 1}`}
              </text>
            )}
          </g>
        ))}
        {rows.map((r, i) =>
          r.admit > r.arrival ? (
            <g key={r.name} className="pdt__wait" data-hl="queue">
              <line className="pdt__hit" x1={pdX(r.arrival)} x2={pdX(r.admit)} y1={mid(i)} y2={mid(i)} />
              <line className="pdt__dash" x1={pdX(r.arrival)} x2={pdX(r.admit)} y1={mid(i)} y2={mid(i)} />
            </g>
          ) : null,
        )}
        <g className="pdt__pre">
          {rows.flatMap((r, i) =>
            r.prefill.map(([a, b, n]) => (
              <rect key={`${r.name}-${a}`} data-req={r.name} data-n={n} x={pdX(a) + 0.4} y={pdY(i)} width={pdX(b) - pdX(a) - 0.8} height={PD.BAR} rx={1.5} />
            )),
          )}
        </g>
        {rows.map((r, i) =>
          r.tx === null ? null : (
            <rect key={r.name} className="pdt__tx" data-hl="transfer" data-req={r.name} x={pdX(r.tx[0]) + 0.4} y={pdY(i) + 2} width={pdX(r.tx[1]) - pdX(r.tx[0]) - 0.8} height={PD.BAR - 4} rx={1} />
          ),
        )}
        <g className="pdt__toks">
          {rows.flatMap((r, i) => r.out.map((t, k) => <circle key={`${r.name}-${k}`} data-req={r.name} cx={pdX(t)} cy={mid(i)} r={1.7} />))}
        </g>
        {rows.map((r, i) => {
          const k = maxGapAt(r);
          const y = pdY(i) + PD.BAR + 4;
          return (
            <g key={r.name} className="pdt__gap" data-hl="gap" data-req={r.name}>
              <line className="pdt__hit" x1={pdX(r.out[k])} x2={pdX(r.out[k + 1])} y1={y} y2={y} />
              <line className="pdt__gapline" x1={pdX(r.out[k])} x2={pdX(r.out[k + 1])} y1={y} y2={y} />
            </g>
          );
        })}
        <g className="pdt__axis">
          <line x1={PD.X0} x2={PD.X1} y1={PD.AXIS_Y} y2={PD.AXIS_Y} />
          {PD_TICKS.map((t) => (
            <g key={t}>
              <line x1={pdX(t)} x2={pdX(t)} y1={PD.AXIS_Y} y2={PD.AXIS_Y + 3} />
              <text x={pdX(t)} y={PD.AXIS_Y + 12} textAnchor="middle">
                {String(t)}
              </text>
            </g>
          ))}
          <text x={PD.W - 2} y={PD.AXIS_Y + 12} textAnchor="end">
            毫秒
          </text>
        </g>
      </Board>
      <div className="pdt__read mono">
        <div className="pdt__grid">
          <span className="pdt__h">请求</span>
          <span className="pdt__h">TTFT</span>
          <span className="pdt__h">最大间隔</span>
          {rows.map((r) => [
            <span key={`${r.name}-n`}>{r.name}</span>,
            <span key={`${r.name}-t`} className="pdt__cell" data-hl="queue">
              <b data-v={`ttft-${r.name}`}>{fmtMs(ttft(r))}</b>
            </span>,
            <span key={`${r.name}-g`} className="pdt__cell" data-hl="gap">
              <b data-v={`gap-${r.name}`}>{fmtMs(maxGap(r))}</b>
            </span>,
          ])}
        </div>
        <p className="pdt__row">
          {'全部做完 '}
          <b data-v="end">{fmtMs(end)}</b>
          {kind === 'colocated' ? ' 毫秒；两张卡各跑了 ' : ' 毫秒；prefill 卡跑了 '}
          <b data-v="busy0">{fmtMs(busy[0])}</b>
          {kind === 'colocated' ? '、' : '，decode 卡跑了 '}
          <b data-v="busy1">{fmtMs(busy[1])}</b>
          {' 毫秒'}
        </p>
      </div>
    </div>
  );
}
