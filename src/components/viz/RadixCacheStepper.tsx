import { PC, PC_CAPACITY, PC_INTERVAL, PC_REQUESTS, pcFrames, pcMeta, pcX, pcY, type PcFrame, type PcView } from '../../lib/prefix-caching';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 5 步的标题和说明：radix tree 的插入、切边、最长前缀命中和删叶子照 SGLang（2312.07104 §3），第 ⑤ 步的混合模型照 Marconi（2411.19379）的问题设定 */
export const RADIX_STEP_DEFS: StepDef[] = [
  {
    title: '① 第一个请求：树是空的，6 个 token 全部新算',
    caption:
      '每个格子是一个 token，一个节点存一段 token 的 KV，左边的点是根。A 是 4 个 token 的系统提示 S1–S4 加上自己的 a1、a2，树是空的，6 个 token 都要算，算完挂在根下面。A 还在跑，引用计数是 1（节点下面的 ×1），引用计数大于 0 的节点不能删；A 做完减回 0，KV 留在树里给后来的请求用。',
  },
  {
    title: '② 匹配停在一条边的中间：把它切成两段',
    caption:
      'B 也以 S1–S4 开头，后面是 b1 b2 b3。从根往下比，A 的节点只有前 4 个 token 相同，匹配停在节点中间：把它切成 S1–S4 和 a1 a2 两个节点，前 4 个 token 的 KV 直接复用，只算 b1 b2 b3，挂成 S1–S4 下面的新叶子。切开不复制 KV，只是把一段 token 分给两个节点。',
  },
  {
    title: '③ 从根往下找最长的公共前缀',
    caption:
      'C 是 S1–S4 a1 a2 c1 c2：从根往下，每一层按下一个 token 找子节点，沿 S1–S4、a1 a2 走到底，命中 6 个，只算 c1 c2。路上的节点引用计数加 1、最后一次用到的时间改成 t3。B 和 C 同时在跑，共用 S1–S4 这一份 KV。',
  },
  {
    title: '④ 显存不够：删最久没用过的叶子，锁着的不删',
    caption:
      'D 要新算 d1 d2 d3，缓存里已有 11 个 token，加起来超过容量 12。只删叶子：删了中间的节点，它下面的节点就接不上根了。没锁的叶子里 c1 c2 最久没用（t3），删掉；b1 b2 b3 是 t2，比它还旧，可 B 还在跑，引用计数是 1，不能删。删掉 c1 c2 以后 a1 a2 成了叶子，下次不够时轮到它。',
  },
  {
    title: '⑤ 混合模型：命中截到最近一份状态',
    caption:
      '换成 attention 层和 SSM 层混合的模型。KV 每个 token 一份，从哪个位置都能接着用；SSM 层只有一个往前滚的状态，要从某个 token 接着算，就得有这个 token 处的状态，而状态很大，不能每个 token 都存（这里每 4 个 token 存一份）。E 是 S1–S4 a1 a2 e1，KV 命中 6 个，第 6 个 token 处没有状态，只能从第 4 个接着算：a1 a2 命中了也用不上，连同 e1 重算 3 个。',
  },
];

const NAMES = ['A', 'B', 'C', 'D', 'E'] as const;

/** 节点的入边：根到第一层是从根点出发，其余从父节点的右端出发；不在同一行时先横、再竖、再横 */
function edgePath(v: PcView, parent: PcView | undefined): string {
  const x = pcX(v);
  const y = pcY(v.row);
  const px = parent ? pcX(parent) + parent.tokens.length * PC.CW : PC.ROOT_X;
  const py = parent ? pcY(parent.row) : pcY(0);
  if (py === y) return `M${px},${y} H${x}`;
  const mx = parent ? px + PC.GAP / 2 : PC.ROOT_X;
  return `M${px},${py} H${mx} V${y} H${x}`;
}

/** 每个状态的节点各链到代码的哪一行：命中的链 match，第 ② 步切出来的下半段链 split，删掉的链 evict，第 ⑤ 步状态没存的链 ckpt */
function keyOf(f: PcFrame, v: PcView): string | undefined {
  if (v.status === 'hit') return 'match';
  if (v.status === 'evicted') return 'evict';
  if (v.status === 'stale') return 'ckpt';
  if (f.split === v.label) return 'split';
  return undefined;
}

function Node({ f, v }: { f: PcFrame; v: PcView }) {
  const x = pcX(v);
  const y = pcY(v.row) - PC.CH / 2;
  const meta = v.status === 'evicted' ? `${pcMeta(v)} 删掉` : pcMeta(v);
  return (
    <>
      <g className={`rdx__node rdx__node--${v.status}`} data-hl={keyOf(f, v)}>
        {v.tokens.map((t, i) => (
          <g key={t}>
            <rect className="rdx__tok" x={x + i * PC.CW} y={y} width={PC.CW} height={PC.CH} rx={2} />
            <text className="rdx__lbl" x={x + i * PC.CW + PC.CW / 2} y={y + PC.CH / 2 + 3} textAnchor="middle">
              {t}
            </text>
          </g>
        ))}
      </g>
      <text className="rdx__meta" x={x + 1} y={y + PC.CH + PC.META} data-hl={v.ref > 0 ? 'lock' : undefined}>
        {meta}
      </text>
    </>
  );
}

function Readouts({ f }: { f: PcFrame }) {
  const toks = PC_REQUESTS[f.name];
  const hitToks = toks.slice(0, f.hit).join(' ');
  const rest = toks.slice(f.hit).join(' ');
  return (
    <>
      <p className="rdx__row">
        {`请求 ${f.name}：`}
        {f.hit > 0 && <b data-v="hit-toks">{hitToks}</b>}
        {f.hit > 0 && rest ? ` ${rest}` : rest}
      </p>
      {f.usable === null ? (
        <p className="rdx__row" data-hl={f.hit > 0 ? 'match' : undefined}>
          {'命中 '}
          <b data-v="hit">{String(f.hit)}</b>
          {' 个 token，新算 '}
          <b data-v="computed">{String(f.computed)}</b>
          {' 个，缓存里 '}
          <b data-v="size">{String(f.size)}</b>
          {` / ${PC_CAPACITY} 个`}
        </p>
      ) : (
        <p className="rdx__row" data-hl="ckpt">
          {'KV 命中 '}
          <b data-v="hit">{String(f.hit)}</b>
          {` 个，状态每 ${PC_INTERVAL} 个 token 存一份：能用 `}
          <b data-v="usable">{String(f.usable)}</b>
          {' 个，重算 '}
          <b data-v="computed">{String(f.computed)}</b>
          {' 个'}
        </p>
      )}
      {f.split && (
        <p className="rdx__row" data-hl="split">
          {`切开一个节点：${hitToks} 留在上面，`}
          <b data-v="split">{f.split}</b>
          {' 挂到下面'}
        </p>
      )}
      {f.evicted.length > 0 && (
        <p className="rdx__row" data-hl="evict">
          {`${f.before} + ${f.computed} > ${PC_CAPACITY}：删掉 `}
          <b data-v="evicted">{f.evicted.join('、')}</b>
          {f.locked.length > 0 && `，更旧的 ${f.locked.join('、')} 锁着`}
        </p>
      )}
    </>
  );
}

/** 第 step 步：上面是 radix tree，下面是读数 */
export function RadixFigure({ step }: { step: number }) {
  const f = pcFrames()[step];
  const byLabel = new Map(f.nodes.map((n) => [n.label, n]));
  const ckpt = f.usable !== null ? f.nodes.find((n) => n.col + n.tokens.length === f.usable) : undefined;
  return (
    <div className="rdx" data-step={step}>
      <Board width={PC.W} height={PC.H} label={`Prefix caching 第 ${step + 1} 步：${RADIX_STEP_DEFS[step].title}`}>
        <g className="rdx__edges">
          {f.nodes.map((n) => (
            <path
              key={n.label}
              className={n.status === 'evicted' ? 'rdx__edge rdx__edge--gone' : 'rdx__edge'}
              d={edgePath(n, n.parent === null ? undefined : byLabel.get(n.parent))}
            />
          ))}
        </g>
        <circle className="rdx__root" cx={PC.ROOT_X} cy={pcY(0)} r={2.5} />
        <text className="rdx__meta" x={PC.ROOT_X} y={pcY(0) - 6} textAnchor="middle">
          根
        </text>
        {f.nodes.map((n) => (
          <Node key={n.label} f={f} v={n} />
        ))}
        {ckpt && (
          <g className="rdx__ckpt" data-hl="ckpt">
            <polygon
              points={`${pcX(ckpt) + ckpt.tokens.length * PC.CW},${pcY(0) - PC.CH / 2 - 4} ${pcX(ckpt) + ckpt.tokens.length * PC.CW + 4},${pcY(0) - PC.CH / 2} ${pcX(ckpt) + ckpt.tokens.length * PC.CW},${pcY(0) - PC.CH / 2 + 4} ${pcX(ckpt) + ckpt.tokens.length * PC.CW - 4},${pcY(0) - PC.CH / 2}`}
            />
            <text x={pcX(ckpt) + ckpt.tokens.length * PC.CW + 7} y={pcY(0) - PC.CH / 2 - 3}>
              {`第 ${f.usable} 个 token 处存了状态`}
            </text>
          </g>
        )}
      </Board>
      <div className="rdx__read mono">
        <Readouts f={f} />
      </div>
      <p className="rdx__note">
        {`示意：容量取 ${PC_CAPACITY} 个 token，一格一个 token。节点下面的 t 是最后一次用到的时间，×n 是引用计数（没写就是 0）。实心的格子是这一步命中、直接复用的，只有主色描边、没有填色的是新算的，灰的是这一步没用到的，虚线框是删掉的叶子，第 ⑤ 步换色的是 KV 在、状态没存的部分。`}
      </p>
    </div>
  );
}

/** prefix-caching 页「图示」的分步动画：A、B、C、D 四个请求依次进 radix tree（插入、切边、最长前缀命中、删最久没用过的叶子），第 ⑤ 步换成混合模型 */
export default function RadixCacheStepper() {
  return (
    <Stepper
      label={`Prefix caching 的 radix tree：容量 ${PC_CAPACITY} 个 token，请求 ${NAMES.slice(0, 4).join('、')} 共用 4 个 token 的系统提示，依次插入、切开一条边、命中最长前缀、删最久没用过的叶子；最后在混合模型上查请求 E，命中截到最近一份状态`}
      steps={RADIX_STEP_DEFS}
    >
      {(step) => <RadixFigure step={step} />}
    </Stepper>
  );
}
