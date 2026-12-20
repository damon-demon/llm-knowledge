import { KD_K, KD_NAMES, KD_TEACHER, KD_TOKENS, KD_Y, KDP, kdpBar, kdPanel, kdpX, type KdKind } from '../../lib/kd-targets';
import { Board } from './primitives/Board';

interface Props {
  kind: KdKind;
}

const STORED_NOTE: Record<KdKind, string> = {
  hard: '（只要数据里的 token）',
  soft: '（整个词表）',
  renorm: '（前 3 个）',
  rest: '（前 3 个，其余由 1 减出）',
};

/**
 * pretraining-distillation 页 Compare 面板（静态）：上文「今天天气很」之后 10 个 token 上的训练目标。
 * 虚线框是老师的完整分布（四个面板一样），主色的条是这一种目标；最后一个槽是「其余」桶，只在 rest 里有。
 * 联动 key：hard、soft、renorm、rest（各自面板的主色条 ↔ pretraining_distillation.py 里定义这种目标的一行）、
 * store（「要存的概率」一行 ↔ 维度表「每个 token 存多少」一列 ↔ topk_storage_bytes 的 return）、
 * grad（「学生等于老师时的梯度」一行 ↔ 维度表「学生等于老师时」一列）。
 */
export default function KdTargetPanel({ kind }: Props) {
  const p = kdPanel(kind);
  const base = KDP.TOP + KDP.PH;
  const bars = p.target.map((q, i) => ({ q, i })).filter((b) => b.q > 0);
  const label = `${KD_NAMES[kind]}：${bars.map((b) => `${KD_TOKENS[b.i]} ${Number(b.q.toFixed(3))}`).join('、')}${p.rest > 0 ? `，其余 ${Number(p.rest.toFixed(3))}` : ''}；要存 ${p.stored} 个概率，学生等于老师时的梯度 ${p.grad}`;
  return (
    <div className="kdp" data-kdp={kind}>
      <Board width={KDP.W} height={KDP.H} label={label} framed={false}>
        <line className="kdp__axis" x1={KDP.X0} y1={base} x2={KDP.W - 4} y2={base} />
        <line className="kdp__grid" x1={KDP.X0} y1={KDP.TOP} x2={KDP.W - 4} y2={KDP.TOP} />
        <text className="kdp__tick" x={KDP.X0 - 4} y={KDP.TOP + 3} textAnchor="end">
          1
        </text>
        <text className="kdp__tick" x={KDP.X0 - 4} y={base + 3} textAnchor="end">
          0
        </text>
        <g className="kdp__teacher">
          {KD_TEACHER.map((t, i) => {
            const tb = kdpBar(t);
            return <rect key={i} x={kdpX(i)} y={tb.y} width={KDP.BAR} height={tb.h} />;
          })}
        </g>
        <g className="kdp__target" data-hl={kind}>
          {bars.map(({ q, i }) => {
            const b = kdpBar(q);
            return <rect key={i} x={kdpX(i)} y={b.y} width={KDP.BAR} height={b.h} />;
          })}
          {p.rest > 0 && <rect className="kdp__rest" x={kdpX(10)} y={kdpBar(p.rest).y} width={KDP.BAR} height={kdpBar(p.rest).h} />}
        </g>
        {KD_TOKENS.map((t, i) => (
          <text key={t} className="kdp__tok" x={kdpX(i) + KDP.BAR / 2} y={KDP.LABEL_Y} textAnchor="middle">
            {t}
          </text>
        ))}
        {p.rest > 0 && (
          <text className="kdp__tok" x={kdpX(10) + KDP.BAR / 2} y={KDP.LABEL_Y} textAnchor="middle">
            其余
          </text>
        )}
        <text className="kdp__tick" x={KDP.W - 4} y={KDP.H - 3} textAnchor="end">
          {`上文「今天天气很」，数据里下一个是「${KD_TOKENS[KD_Y]}」，K = ${KD_K}`}
        </text>
      </Board>
      <div className="kdp__read">
        <p className="kdp__row" data-hl="store">
          {'要存的概率：'}
          <b data-v="stored">{String(p.stored)}</b>
          {` 个${STORED_NOTE[kind]}`}
        </p>
        <p className="kdp__row" data-hl="grad">
          {'学生等于老师时的梯度：'}
          <b data-v="grad">{p.grad}</b>
        </p>
      </div>
    </div>
  );
}
