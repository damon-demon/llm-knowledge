import {
  f1,
  f3,
  FA_BLOCK,
  FA_BW,
  FA_D,
  FA_DECODE_ROW,
  FA_GRID,
  FA_MINI,
  FA_N,
  FA_Q_BLOCK,
  FA_S,
  FA_STEP_COUNT,
  faX,
  faY,
  frameAt,
  FX,
  kvBlocks,
  loopTrace,
  mX,
  mY,
  nBlocks,
  onlineRow,
  pairCount,
  rescales,
  splitKv,
  standardTraffic,
  tiledTraffic,
  type FaCell,
} from '../../lib/flash-attention';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 6 步的标题和说明：机制照 2205.14135、2307.08691 和 Flash-Decoding 的博客（2023 年 10 月） */
export const FA_STEP_DEFS: StepDef[] = [
  {
    title: '① 标准 attention：S 和 P 整个进出 HBM',
    caption:
      '8 个 token，head 维度 d = 2，每格是一个 query 对一个 key 的分数。标准实现分三步：读 Q、K 算 S = QKᵀ / √d，写进 HBM；读出 S 算 softmax，得到的 P 写回 HBM；读 P 和 V 算 O，写回 HBM。S、P 都是 N × N（N 是 token 数），这两个矩阵各写一遍、读一遍就是 4N² = 256 个数，读 Q、K、V 和写 O 只有 4Nd = 64 个。N 越长，N² 这一项越占大头。',
  },
  {
    title: '② 分块：Q 块留在 SRAM，K、V 块依次读进来',
    caption:
      'FlashAttention 把 Q、K、V 沿序列切成块（这里块长 2），一次只把几块读进片上的 SRAM 算。图里按 FlashAttention-2 的循环顺序画：Q 块 3（第 6、7 行）留在 SRAM，K、V 块 0 到 3 依次读进来，每读一块只算这一块的 2 × 2 个分数，用完就丢。每行只记三样：到目前为止的最大分数 m、exp(s − m) 的和 ℓ、还没除以 ℓ 的输出 O。S、P 一个数也不写进 HBM：整个前向读一遍 Q，每个 Q 块各读一遍 K、V，最后写 O 和每行一个 logsumexp。',
  },
  {
    title: '③ rescale：m 变大时，旧的 ℓ 和 O 先乘上 exp(m_旧 − m_新)',
    caption:
      '第 6 行读到 K、V 块 2 时出现 2.5，比原来的 m = 1.0 大：之前攒的 ℓ 和 O 都是按 exp(s − 1.0) 算的，乘上 exp(1.0 − 2.5) ≈ 0.223 就换成按新的 m 算，再加上这一块。第 7 行在块 1、块 3 各换一次。读完所有块，O 除以 ℓ 就是这一行 softmax 加权的结果，数学上和一次算整行相等。每行还存下 logsumexp = m + log ℓ：反向传播靠它重算 P，第 ⑥ 步合并也要用它。',
  },
  {
    title: '④ causal：对角线以上的块整块跳过',
    caption:
      'causal attention 里第 r 行只看位置不超过 r 的 key，所以 Q 块 i 只用到 K、V 块 0 到 i：16 个块里算 10 个，对角线以上的 6 个整块不读、不算。只有对角线上的 4 个块要逐格遮，每块遮掉 1 格。HBM 读写从 168 个数降到 120 个，省下的是那 6 个块的 K、V；标准实现照样把整个 S、P 写进 HBM，带不带 causal 都是 320。块数多时，要算的块接近一半。',
  },
  {
    title: '⑤ FlashAttention-2：外层循环换成 Q 块',
    caption:
      'FlashAttention（2205.14135）外层循环 K、V 块、内层循环 Q 块：每算一对块，都要把这个 Q 块的 O、ℓ、m 从 HBM 读出来、更新、写回，O 每一步都除好 ℓ。FlashAttention-2（2307.08691）把两层循环对调：一个 Q 块的 O、ℓ、m 一直留在片上，O 在循环里不除以 ℓ，读完所有 K、V 块才除一次，再写回 O 和 logsumexp。外层的 Q 块互不依赖，可以交给不同的线程块同时算：除了 batch 和 head，序列长度这一维也能并行，序列长、batch 小的时候更能用满 GPU。',
  },
  {
    title: '⑥ decode：split-KV，各段算完按 logsumexp 合并',
    caption:
      'decode 时每个请求一步只有 1 个 query（这里拿第 7 行当新 token，它看全部 8 个 key）。Flash-Decoding 的博客指出，FlashAttention 按 batch 和 query 的块并行，batch 比 GPU 上流式多处理器的个数（A100 是 108 个）还少时只用得上 GPU 的一小部分。Flash-Decoding 把 K、V 沿序列切成几段（这里 4 段），各段并行算出自己归一化好的输出和 logsumexp；最后按 exp(lse_段 − lse) 加权相加，lse 是 4 段的 logsumexp 再取一次 logsumexp。合并出的 lse 和第 ③ 步整行算的一样。',
  },
];

if (FA_STEP_DEFS.length !== FA_STEP_COUNT) throw new Error('FA_STEP_DEFS must match FA_STEP_COUNT');

const T = nBlocks(FA_N, FA_BLOCK);
const STD = standardTraffic(FA_N, FA_D);
const TILED = tiledTraffic(FA_N, FA_D, FA_BLOCK, FA_BLOCK, false);
const CAUSAL = tiledTraffic(FA_N, FA_D, FA_BLOCK, FA_BLOCK, true);
const ROWS = [FA_Q_BLOCK * FA_BLOCK, FA_Q_BLOCK * FA_BLOCK + 1];
const ONLINE = ROWS.map((r) => onlineRow(FA_S[r], FA_BLOCK));
const SPLIT = splitKv(FA_S[FA_DECODE_ROW], FA_BLOCK);
const FA1 = loopTrace('fa1', T);
const FA2 = loopTrace('fa2', T);
const SKIPPED = Array.from({ length: T }, (_, i) =>
  Array.from({ length: T }, (_, j) => j).filter((j) => j >= kvBlocks(i, FA_N, FA_BLOCK, FA_BLOCK, true)).map((j) => [i, j] as const),
).flat();

function Cell({ r, c, kind, numbered }: { r: number; c: number; kind: FaCell; numbered: boolean }) {
  return (
    <g className={`fax__cell fax__cell--${kind}`} data-rc={`${r}-${c}`} data-hl={kind === 'tile' ? 'tile' : kind === 'max' ? 'rescale' : undefined}>
      <rect x={faX(c)} y={faY(r)} width={FX.CELL} height={FX.CELL} rx={2} />
      {numbered && (
        <text x={faX(c) + FX.CELL / 2} y={faY(r) + FX.CELL / 2} textAnchor="middle" dominantBaseline="central">
          {f1(FA_S[r][c])}
        </text>
      )}
    </g>
  );
}

function Grid({ step }: { step: number }) {
  const f = frameAt(step);
  return (
    <>
      <text className="fax__head" x={FX.X0 + FA_GRID / 2} y={FX.HEAD_T} textAnchor="middle">
        K、V 块
      </text>
      {Array.from({ length: T }, (_, j) => (
        <text key={j} className="fax__head" x={faX(j * FA_BLOCK) + FA_BW / 2} y={FX.HEAD_Y} textAnchor="middle">
          {String(j)}
        </text>
      ))}
      {Array.from({ length: T }, (_, i) => (
        <text key={i} className="fax__label" x={FX.X0 - 6} y={faY(i * FA_BLOCK) + FA_BW / 2} textAnchor="end" dominantBaseline="central">
          {`Q 块 ${i}`}
        </text>
      ))}
      {f.cells.map((row, r) =>
        row.map((kind, c) => (kind === 'skip' ? null : <Cell key={`${r}-${c}`} r={r} c={c} kind={kind} numbered={f.numbered.includes(r)} />)),
      )}
      {step === 3 &&
        SKIPPED.map(([i, j]) => (
          <g key={`${i}-${j}`} className="fax__skip" data-hl="skip" data-ij={`${i}-${j}`}>
            <rect x={faX(j * FA_BLOCK)} y={faY(i * FA_BLOCK)} width={FA_BW} height={FA_BW} rx={3} />
            <text x={faX(j * FA_BLOCK) + FA_BW / 2} y={faY(i * FA_BLOCK) + FA_BW / 2} textAnchor="middle" dominantBaseline="central">
              跳过
            </text>
          </g>
        ))}
    </>
  );
}

const ORDER_TITLES = [
  ['FlashAttention', '外层循环：K、V 块'],
  ['FlashAttention-2', '外层循环：Q 块'],
];

function Order() {
  return (
    <>
      {[FA1, FA2].map((tr, g) => (
        <g key={g} className={`fax__mini fax__mini--${g === 0 ? 'fa1' : 'fa2'}`} data-hl={g === 1 ? 'order' : undefined}>
          <text className="fax__title" x={FX.M_X[g] + FA_MINI / 2} y={FX.M_T1} textAnchor="middle">
            {ORDER_TITLES[g][0]}
          </text>
          <text className="fax__head" x={FX.M_X[g] + FA_MINI / 2} y={FX.M_T2} textAnchor="middle">
            {ORDER_TITLES[g][1]}
          </text>
          <text className="fax__head" x={FX.M_X[g] - 4} y={mY(0) + FX.M_CELL / 2} textAnchor="end" dominantBaseline="central">
            Q 块 ↓
          </text>
          <text className="fax__head" x={FX.M_X[g] + FA_MINI / 2} y={mY(T - 1) + FX.M_CELL + 13} textAnchor="middle">
            K、V 块 →
          </text>
          {tr.visit.map((row, i) =>
            row.map((k, j) => (
              <g key={`${i}-${j}`} className="fax__mc" data-ij={`${i}-${j}`}>
                <rect x={mX(g, j)} y={mY(i)} width={FX.M_CELL} height={FX.M_CELL} rx={2} />
                <text x={mX(g, j) + FX.M_CELL / 2} y={mY(i) + FX.M_CELL / 2} textAnchor="middle" dominantBaseline="central">
                  {String(k)}
                </text>
              </g>
            )),
          )}
        </g>
      ))}
    </>
  );
}

function Decode() {
  const r = FA_DECODE_ROW;
  const cx = FX.X0 + FA_GRID / 2;
  return (
    <>
      {Array.from({ length: T }, (_, j) => (
        <text key={j} className="fax__head" x={faX(j * FA_BLOCK) + FA_BW / 2} y={FX.D_HEAD_Y} textAnchor="middle">
          {`段 ${j}`}
        </text>
      ))}
      <text className="fax__label" x={FX.X0 - 6} y={FX.D_Y + FX.CELL / 2} textAnchor="end" dominantBaseline="central">
        新 token
      </text>
      {FA_S[r].map((s, c) => (
        <g key={c} className="fax__cell fax__cell--done" data-rc={`${r}-${c}`}>
          <rect x={faX(c)} y={FX.D_Y} width={FX.CELL} height={FX.CELL} rx={2} />
          <text x={faX(c) + FX.CELL / 2} y={FX.D_Y + FX.CELL / 2} textAnchor="middle" dominantBaseline="central">
            {f1(s)}
          </text>
        </g>
      ))}
      <g className="fax__merge" data-hl="merge">
        {SPLIT.parts.map((p, j) => {
          const x0 = faX(j * FA_BLOCK);
          const x1 = x0 + FA_BW;
          const y = FX.D_Y + FX.CELL + 4;
          return (
            <g key={j} className="fax__seg" data-j={j}>
              <path className="fax__brace" d={`M${x0} ${y} V${y + 4} H${x1} V${y}`} />
              <text className="fax__lse" x={(x0 + x1) / 2} y={FX.D_LSE_Y} textAnchor="middle">
                {f3(p)}
              </text>
              <line x1={(x0 + x1) / 2} y1={FX.D_LSE_Y + 6} x2={cx} y2={FX.D_BOX_Y} />
            </g>
          );
        })}
        <rect className="fax__box" x={cx - FX.D_BOX_W / 2} y={FX.D_BOX_Y} width={FX.D_BOX_W} height={FX.D_BOX_H} rx={4} />
        <text className="fax__boxtext" x={cx} y={FX.D_BOX_Y + FX.D_BOX_H / 2} textAnchor="middle" dominantBaseline="central">
          {`按 logsumexp 合并：${f3(SPLIT.lse)}`}
        </text>
      </g>
      <text className="fax__head" x={FX.X0 - 6} y={FX.D_LSE_Y} textAnchor="end">
        lse
      </text>
    </>
  );
}

/** 每一步图下面的读数（HTML，data-v 是读数，data-hl 和代码联动） */
function Readouts({ step }: { step: number }) {
  if (step === 0)
    return (
      <>
        <p className="fax__row">
          {'HBM 读写 '}
          <b data-v="hbm">{String(STD.total)}</b>
          {' 个数'}
        </p>
        <p className="fax__row">
          {'S、P 各写一遍、读一遍 '}
          <b data-v="sp">{String(STD.sp)}</b>
          {'，读 Q、K、V 和写 O '}
          <b data-v="qkvo">{String(STD.qkvo)}</b>
        </p>
      </>
    );
  if (step === 1) {
    const [a, b] = ONLINE.map((o) => o.steps[0]);
    return (
      <>
        <p className="fax__row" data-hl="tile">
          {`读完 K、V 块 0：第 ${ROWS[0]} 行 m = `}
          <b data-v="m6">{f1(a.m)}</b>
          {'、ℓ = '}
          <b data-v="l6">{f3(a.l)}</b>
          {`，第 ${ROWS[1]} 行 m = `}
          <b data-v="m7">{f1(b.m)}</b>
          {'、ℓ = '}
          <b data-v="l7">{f3(b.l)}</b>
        </p>
        <p className="fax__row">
          {'整个前向 HBM 读写 '}
          <b data-v="hbm">{String(TILED.total)}</b>
          {` 个数：读 Q ${TILED.q}，读 K、V `}
          <b data-v="kv">{String(TILED.kv)}</b>
          {`（每个 Q 块各读一遍），写 O ${TILED.o}、logsumexp ${TILED.lse}`}
        </p>
      </>
    );
  }
  if (step === 2) {
    const [a, b] = ONLINE.map((o) => rescales(o.steps));
    return (
      <>
        {ONLINE.map((o, k) => (
          <p key={k} className="fax__row">
            {`第 ${ROWS[k]} 行的 m：`}
            <b data-v={`m${ROWS[k]}`}>{o.steps.map((s) => f1(s.m)).join(' → ')}</b>
          </p>
        ))}
        <p className="fax__row" data-hl="rescale">
          {'rescale '}
          <b data-v="rescales">{String(a.length + b.length)}</b>
          {` 次：第 ${ROWS[0]} 行乘上 `}
          <b data-v="f6">{a.map((s) => f3(s.scale)).join('、')}</b>
          {`，第 ${ROWS[1]} 行乘上 `}
          <b data-v="f7">{b.map((s) => f3(s.scale)).join('、')}</b>
        </p>
        <p className="fax__row">
          {`每行存下的 logsumexp：第 ${ROWS[0]} 行 `}
          <b data-v="lse6">{f3(ONLINE[0].lse)}</b>
          {`，第 ${ROWS[1]} 行 `}
          <b data-v="lse7">{f3(ONLINE[1].lse)}</b>
        </p>
      </>
    );
  }
  if (step === 3) {
    const pairs = pairCount(FA_N, FA_BLOCK, FA_BLOCK, true);
    return (
      <>
        <p className="fax__row" data-hl="skip">
          {'算的块 '}
          <b data-v="blocks">{`${pairs} / ${T * T}`}</b>
          {'，整块跳过 '}
          <b data-v="skip">{String(SKIPPED.length)}</b>
          {' 个'}
        </p>
        <p className="fax__row">
          {'对角线上的块里遮掉的格子 '}
          <b data-v="masked">{String(frameAt(3).cells.flat().filter((k) => k === 'mask').length)}</b>
          {' 个'}
        </p>
        <p className="fax__row">
          {'HBM 读写 '}
          <b data-v="hbm">{String(CAUSAL.total)}</b>
          {` 个数（不带 causal 是 ${TILED.total}，标准实现是 ${STD.total}）`}
        </p>
      </>
    );
  }
  if (step === 4)
    return (
      <>
        <p className="fax__row">
          {'FlashAttention：每算一对块写回一次这个 Q 块的 O、ℓ、m，O 写回 '}
          <b data-v="o1">{String(FA1.oWrites)}</b>
          {' 次'}
        </p>
        <p className="fax__row" data-hl="order">
          {'FlashAttention-2：每个 Q 块读完所有 K、V 块才写一次 O 和 logsumexp，O 写回 '}
          <b data-v="o2">{String(FA2.oWrites)}</b>
          {' 次，'}
          <b data-v="par">{String(T)}</b>
          {' 个 Q 块可以同时算'}
        </p>
      </>
    );
  return (
    <>
      <p className="fax__row">
        {'4 段各自的 logsumexp：'}
        <b data-v="parts">{SPLIT.parts.map(f3).join('、')}</b>
      </p>
      <p className="fax__row" data-hl="merge">
        {'合并的权重 exp(lse_段 − lse)：'}
        <b data-v="weights">{SPLIT.weights.map(f3).join('、')}</b>
      </p>
      <p className="fax__row">
        {'合并后 lse = '}
        <b data-v="lse">{f3(SPLIT.lse)}</b>
        {`，和第 ③ 步第 ${FA_DECODE_ROW} 行整行算的 `}
        <b data-v="full">{f3(ONLINE[1].lse)}</b>
        {' 一样'}
      </p>
    </>
  );
}

/** 第 step 步：上面是分数格子（第 ⑤ 步换成两种循环顺序，第 ⑥ 步只画 decode 的一行），下面是读数 */
export function FlashFigure({ step }: { step: number }) {
  const { layout } = frameAt(step);
  return (
    <div className="fax" data-step={step}>
      <Board width={FX.W} height={FX.H} label={`FlashAttention 第 ${step + 1} 步：${FA_STEP_DEFS[step].title}`}>
        {layout === 'grid' && <Grid step={step} />}
        {layout === 'order' && <Order />}
        {layout === 'decode' && <Decode />}
      </Board>
      <div className="fax__read mono">
        <Readouts step={step} />
      </div>
      <p className="fax__note">示意：分数是随手取的一张 8 × 8 表；head 维度 d 取 2、块长取 2（FlashAttention-2 的论文里块常取 64 或 128）；HBM 读写按「数」计，不乘每个数的字节数。</p>
    </div>
  );
}

/** flash-attention 页「图示」的分步动画：标准实现 → 分块 → rescale → causal 跳块 → FlashAttention-2 的循环顺序 → decode 的 split-KV */
export default function FlashAttentionStepper() {
  return (
    <Stepper
      label="FlashAttention 怎样少读写 HBM：8 个 token、块长 2，从标准实现把 S、P 整个写进 HBM，到分块和在线 softmax、rescale、causal 整块跳过、FlashAttention-2 的循环顺序和 decode 时的 split-KV"
      steps={FA_STEP_DEFS}
    >
      {(step) => <FlashFigure step={step} />}
    </Stepper>
  );
}
