import {
  SH_BONUS,
  SH_GAMMA,
  SH_GOAL,
  SH_K,
  SH_KIND_LABEL,
  SH_KINDS,
  SH_MOVES,
  SH_S,
  SH_START,
  SHX,
  shCX,
  shCY,
  shFmt,
  shGamma,
  shK,
  shReadout,
  shResult,
  type ShKind,
} from '../../lib/reward-shaping';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  kind: ShKind;
  k: number;
  gamma: number;
}

const cells = Array.from({ length: SH_S }, (_, s) => s);

/** 一个箭头：从格子中心偏上 AY 处朝方向 a 画，末端是一个小三角 */
function arrow(s: number, a: number) {
  const [dy, dx] = SH_MOVES[a];
  const cx = shCX(s);
  const cy = shCY(s) + SHX.AY;
  const [r0, r1] = SHX.ARROW;
  const x1 = cx + dx * r1;
  const y1 = cy + dy * r1;
  const head = `M ${x1 + dx * 4} ${y1 + dy * 4} L ${x1 - dy * 3.5} ${y1 + dx * 3.5} L ${x1 + dy * 3.5} ${y1 - dx * 3.5} Z`;
  return { line: [cx + dx * r0, cy + dy * r0, x1, y1] as const, head };
}

/**
 * 5 × 5 的网格：每格画最优动作的箭头（并列的都画）和 shaping 以后的 V′，目标是主色的格子，奖励格（第三种 shaping）是警示色的格子；
 * 和不加 shaping 时最优动作不同的格子套一圈警示色的框，主色的折线是从起点出发的轨迹。
 * 联动 key：same（变了的格子和第一行读数 ↔ reward_shaping.py 里比较最优动作集合的一行）、path（轨迹和第二行 ↔ rollout 里走一步的一行）、
 * phi（势函数那一种的最后一行 ↔ potential_shaping 里算附加项的一行）、bonus（奖励格和奖励格那一种的最后一行 ↔ repeatable_bonus 里加奖励的一行）。
 */
export function ShapingPlot({ kind, k, gamma }: Props) {
  const res = shResult(kind, k, gamma);
  const rows = shReadout(res);
  const pts = res.path.map((s) => `${shCX(s)},${shCY(s) + SHX.AY}`).join(' ');
  const half = SHX.CELL / 2;
  return (
    <div className="shx" data-kind={kind} data-k={shFmt(k)} data-gamma={shFmt(gamma)}>
      <Board
        width={SHX.W}
        height={SHX.H}
        label={`5 × 5 的网格世界，${SH_KIND_LABEL[kind]}，k = ${shFmt(k)}，γ = ${shFmt(gamma)}：${rows[0].pre}${rows[0].val}${rows[0].post}；${rows[1].pre}${rows[1].val}${rows[1].post}`}
      >
        {cells.map((s) => (
          <rect
            key={`c${s}`}
            className={`shx__cell${s === SH_GOAL ? ' shx__cell--goal' : ''}`}
            x={shCX(s) - half}
            y={shCY(s) - half}
            width={SHX.CELL}
            height={SHX.CELL}
          />
        ))}
        {kind === 'bonus' && (
          <g className="shx__bonus" data-hl="bonus">
            <rect className="shx__bcell" x={shCX(SH_BONUS) - half + 2} y={shCY(SH_BONUS) - half + 2} width={SHX.CELL - 4} height={SHX.CELL - 4} rx={3} />
          </g>
        )}
        {res.changed.length > 0 && (
          <g className="shx__changed" data-hl="same">
            {res.changed.map((s) => (
              <rect
                key={`x${s}`}
                className={`shx__ring${s === SH_BONUS && kind === 'bonus' ? ' shx__ring--bonus' : ''}`}
                x={shCX(s) - half + 4}
                y={shCY(s) - half + 4}
                width={SHX.CELL - 8}
                height={SHX.CELL - 8}
                rx={4}
              />
            ))}
          </g>
        )}
        {/* 轨迹是半透明的宽线，画在箭头和数字下面，不挡住它们 */}
        <g className="shx__path" data-hl="path">
          <polyline className="shx__hit" points={pts} />
          <polyline className="shx__line" points={pts} />
          <circle className="shx__dot" cx={shCX(SH_START)} cy={shCY(SH_START) + SHX.AY} r={3} />
        </g>
        {cells
          .filter((s) => s !== SH_GOAL)
          .flatMap((s) =>
            res.best[s].flatMap((on, a) => {
              if (!on) return [];
              const { line, head } = arrow(s, a);
              return [
                <g key={`a${s}-${a}`} className="shx__arrow">
                  <line x1={line[0]} y1={line[1]} x2={line[2]} y2={line[3]} />
                  <path d={head} />
                </g>,
              ];
            }),
          )}
        {cells
          .filter((s) => s !== SH_GOAL)
          .map((s) => (
            <text key={`v${s}`} className="shx__v" x={shCX(s)} y={shCY(s) + SHX.VY} textAnchor="middle">
              {shFmt(res.V[s])}
            </text>
          ))}
        {/* 「+k」和「目标」「起点」一样最后画、不带 data-hl：轨迹和箭头经过奖励格时不盖住它 */}
        {kind === 'bonus' && (
          <text className="shx__blab" x={shCX(SH_BONUS) + half - 5} y={shCY(SH_BONUS) - half + 11} textAnchor="end">
            {`+${shFmt(k)}`}
          </text>
        )}
        <text className="shx__lab shx__lab--goal" x={shCX(SH_GOAL)} y={shCY(SH_GOAL) + 4} textAnchor="middle">
          目标
        </text>
        <text className="shx__lab" x={shCX(SH_START) - half + 5} y={shCY(SH_START) - half + 11}>
          起点
        </text>
      </Board>
      <div className="shx__read mono">
        {rows.map((r) => (
          <p key={r.v} className="shx__row" data-hl={r.key ?? undefined}>
            {r.pre}
            <b data-v={r.v}>{r.val}</b>
            {r.post}
          </p>
        ))}
      </div>
    </div>
  );
}

/** 切换三种 shaping，拖动系数 k 和折扣 γ，看值迭代的最优策略、从起点出发的轨迹和两种回报（reward-shaping 页「图示」） */
export default function ShapingExplorer() {
  const steps = (r: { MIN: number; MAX: number; STEP: number }) => Math.round((r.MAX - r.MIN) / r.STEP);
  return (
    <Explorable
      label="Reward shaping 的网格世界：切换不加、势函数和可以反复领取的奖励格三种 shaping，拖动系数 k 和折扣 γ，看最优策略、从起点出发的轨迹、原始回报和 shaping 以后的回报"
      params={[
        { key: 'kind', label: 'shaping', min: 0, max: SH_KINDS.length - 1, initial: 0, format: (v) => SH_KIND_LABEL[SH_KINDS[v]] },
        { key: 'k', label: '系数 k', min: 0, max: steps(SH_K), initial: Math.round((SH_K.INIT - SH_K.MIN) / SH_K.STEP), format: (v) => shFmt(shK(v)) },
        { key: 'gamma', label: '折扣 γ', min: 0, max: steps(SH_GAMMA), initial: Math.round((SH_GAMMA.INIT - SH_GAMMA.MIN) / SH_GAMMA.STEP), format: (v) => shFmt(shGamma(v)) },
      ]}
    >
      {({ kind, k, gamma }) => (
        <>
          <ShapingPlot kind={SH_KINDS[kind]} k={shK(k)} gamma={shGamma(gamma)} />
          <p className="shx__note">
            {'确定的 5 × 5 网格：每步上、下、左、右走一格，出界留在原地；走进目标得 1，回合结束，别的 reward 都是 0，所以不加 shaping 时最优策略就是走最短路。势函数取 Φ(s) = −k·d(s)，d 是到目标的曼哈顿距离，目标上是 0，每一步加 γΦ(s′) − Φ(s)。奖励格那一种每走到奖励格一次加 k，离开再回来还能再领。箭头是最优动作（并列的都画），格子里的数是 shaping 以后的 V′。全部由值迭代算出（残差小于 10⁻¹²），示意。'}
          </p>
        </>
      )}
    </Explorable>
  );
}
