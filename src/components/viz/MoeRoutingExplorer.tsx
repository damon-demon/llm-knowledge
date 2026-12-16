import { capY, cellY, chipW, chipX, colW, colX, expertChoice, MR, MR_E, MR_INIT, MR_K, MR_T, tokenChoice } from '../../lib/moe-routing';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

const MODES = ['token 选 expert', 'expert 选 token'] as const;
const fmtAvg = (v: number): string => String(Math.round(v * 100) / 100);

interface Props {
  /** 0：token 选 expert；1：expert 选 token */
  mode: number;
  /** expert 数 */
  experts: number;
  /** 每个 token 选几个 expert（expert 选 token 时只用来算容量） */
  k: number;
  /** 容量因子 */
  cf: number;
}

/**
 * 上面每个 expert 一列，一格是送到这个 expert 的一个 token（格子里是 token 编号，从下往上按到达顺序），虚线是容量 C，超出容量被丢掉的格子是灰色虚线框；
 * 下面一行是每个 token 实际经过几个 expert，一个都没有的是警示色虚线框。
 * 联动 key：topk（下面一行、读数第一行 ↔ moe_basics.py 里取 top-k 的一行）；cap（容量线、读数第二行 ↔ expert_capacity 的 return）；
 * drop（被丢掉的格子、读数第三行 ↔ dispatch 里按容量留下的一行）。容量线是细线：透明的宽命中线单独放在 mrx__caphit 里、画在被丢掉的格子下面，可见的虚线和 C=… 在 mrx__cap 里、画在格子上面。
 */
export function MoeRoutingPlot({ mode, experts, k, cf }: Props) {
  const r = mode === 0 ? tokenChoice(experts, k, cf) : expertChoice(experts, k, cf);
  const w = colW(experts);
  const y = capY(r.cap);
  const kept = r.columns.flatMap((col, e) => col.map((s, i) => ({ ...s, e, i }))).filter((s) => s.kept);
  const drops = r.columns.flatMap((col, e) => col.map((s, i) => ({ ...s, e, i }))).filter((s) => !s.kept);
  const most = Math.max(...r.perToken);
  const cfText = cf.toFixed(2);
  return (
    <div className="mrx" data-mode={mode}>
      <Board
        width={MR.W}
        height={MR.H}
        label={`${MODES[mode]}：${MR_T} 个 token、${experts} 个 expert、k = ${k}、容量因子 ${cfText}，每个 expert 的容量 ${r.cap}，丢掉 ${r.dropped} 次分配，${r.idle} 个 token 没有 expert`}
      >
        <text className="mrx__title" x={MR.X0} y={MR.TOP - 6}>
          {mode === 0 ? '每个 expert 收到的 token（从下往上按到达顺序）' : '每个 expert 选中的 token（按编号）'}
        </text>
        <line className="mrx__axis" x1={MR.X0} y1={MR.BASE} x2={MR.X1} y2={MR.BASE} />
        {r.columns.map((_, e) => (
          <text key={e} className="mrx__expert" x={colX(experts, e) + w / 2} y={MR.EXPERT_Y} textAnchor="middle">
            {`e${e}`}
          </text>
        ))}
        {kept.map((s) => (
          <g key={`${s.e}-${s.i}`} className="mrx__cell">
            <rect x={colX(experts, s.e) + 1} y={cellY(s.i) + 0.5} width={w - 2} height={MR.CELL_H - 1} rx={1.5} />
            <text x={colX(experts, s.e) + w / 2} y={cellY(s.i) + 7.5} textAnchor="middle">
              {String(s.token)}
            </text>
          </g>
        ))}
        <g className="mrx__caphit" data-hl="cap">
          <line className="mrx__hit" x1={MR.X0} y1={y} x2={MR.X1} y2={y} />
        </g>
        <g className="mrx__drops" data-hl="drop">
          {drops.map((s) => (
            <g key={`${s.e}-${s.i}`} className="mrx__drop">
              <rect x={colX(experts, s.e) + 1} y={cellY(s.i) + 0.5} width={w - 2} height={MR.CELL_H - 1} rx={1.5} />
              <text x={colX(experts, s.e) + w / 2} y={cellY(s.i) + 7.5} textAnchor="middle">
                {String(s.token)}
              </text>
            </g>
          ))}
        </g>
        <g className="mrx__cap" data-hl="cap">
          <line className="mrx__capline" x1={MR.X0} y1={y} x2={MR.X1} y2={y} />
          <text x={MR.X0 - 3} y={y + 3} textAnchor="end">
            {`C=${r.cap}`}
          </text>
        </g>
        <text className="mrx__title" x={MR.X0} y={MR.TOKEN_TITLE_Y}>
          每个 token 实际经过的 expert 数
        </text>
        <g className="mrx__tokens" data-hl="topk">
          {r.perToken.map((n, t) => (
            <g key={t} className={n === 0 ? 'mrx__chip mrx__chip--idle' : 'mrx__chip'}>
              <rect x={chipX(t) + 1} y={MR.CHIP_Y} width={chipW - 2} height={MR.CHIP_H} rx={2} />
              <text x={chipX(t) + chipW / 2} y={MR.CHIP_Y + 10} textAnchor="middle">
                {String(n)}
              </text>
            </g>
          ))}
        </g>
        {r.perToken.map((_, t) => (
          <text key={t} className="mrx__index" x={chipX(t) + chipW / 2} y={MR.INDEX_Y} textAnchor="middle">
            {String(t)}
          </text>
        ))}
      </Board>
      <div className="mrx__read mono">
        {mode === 0 ? (
          <p className="mrx__row" data-hl="topk">
            {'每个 token 选 '}
            <b data-v="k">{String(k)}</b>
            {' 个 expert，激活 '}
            <b data-v="ratio">{`${k}/${experts}`}</b>
            {' 的 expert 参数'}
          </p>
        ) : (
          <p className="mrx__row" data-hl="topk">
            {'每个 expert 选 '}
            <b data-v="pick">{String(Math.min(r.cap, MR_T))}</b>
            {' 个 token，平均每个 token '}
            <b data-v="avg">{fmtAvg((experts * Math.min(r.cap, MR_T)) / MR_T)}</b>
            {' 个 expert'}
          </p>
        )}
        <p className="mrx__row" data-hl="cap">
          {`容量 C = ⌈${cfText} × ${k} × ${MR_T} / ${experts}⌉ = `}
          <b data-v="cap">{String(r.cap)}</b>
        </p>
        {mode === 0 ? (
          <p className="mrx__row" data-hl="drop">
            {'丢掉 '}
            <b data-v="drop">{String(r.dropped)}</b>
            {' 次分配，'}
            <b data-v="idle">{String(r.idle)}</b>
            {' 个 token 一个 expert 都没分到'}
          </p>
        ) : (
          <p className="mrx__row" data-hl="drop">
            {'不丢分配；'}
            <b data-v="idle">{String(r.idle)}</b>
            {' 个 token 没有 expert，最多的一个 token 有 '}
            <b data-v="most">{String(most)}</b>
            {' 个'}
          </p>
        )}
      </div>
    </div>
  );
}

/** 切换路由方式，拖动 expert 数、k 和容量因子，看每个 expert 收到多少 token、丢掉多少（moe-basics 页「图示」） */
export default function MoeRoutingExplorer() {
  return (
    <Explorable
      label="MoE 的路由和容量：切换由 token 选 expert 还是由 expert 选 token，拖动 expert 数、k 和容量因子，看每个 expert 收到的 token、容量线和被丢掉的分配"
      params={[
        { key: 'mode', label: '谁来选', min: 0, max: 1, initial: MR_INIT.mode, format: (v) => (v === 0 ? 'token' : 'expert') },
        { key: 'e', label: 'expert 数 E', min: 0, max: 2, initial: MR_INIT.e, format: (v) => String(MR_E[v]) },
        { key: 'k', label: 'top-k', min: 0, max: 2, initial: MR_INIT.k, format: (v) => String(MR_K[v]) },
        { key: 'cf', label: '容量因子', min: 2, max: 8, initial: MR_INIT.cf, format: (v) => (v / 4).toFixed(2) },
      ]}
    >
      {({ mode, e, k, cf }) => (
        <>
          <MoeRoutingPlot mode={mode} experts={MR_E[e]} k={MR_K[k]} cf={cf / 4} />
          <p className="mrx__note">
            {`${MR_T} 个 token 的 router 打分按一个固定的公式生成，编号小的 expert 略占便宜。token 选 expert 时，先排所有 token 的第一选择、再排第二选择，同一轮按 token 顺序先到先得（GShard 的排队顺序），超出容量的分配被丢掉，这个 token 少经过一个 expert，全被丢掉时只走残差；expert 选 token 时每个 expert 正好取 C 个（C 超过 ${MR_T} 时取全部 token），不丢，但可能有 token 一个都没分到。示意：打分是假设的，负载和容量按规则精确算出。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
