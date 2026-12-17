/**
 * prefix-caching「图示」：SGLang 式的 radix tree，容量 12 个 token 的 KV，5 个请求一步一步来（示意）。
 * 每条边上是一段 token，节点存这段 token 的 KV；新请求从根往下找最长的公共前缀，命中的部分不用再算，没命中的部分插成新的叶子，
 * 插在一条边中间时把这条边切成两段。显存不够时删最久没用过的叶子，引用计数大于 0（正在被请求用着）的节点不删。
 * 和 solutions/inference/prefix_caching.py 的 RadixCache 是同一个算法：同一串请求得到同样的树、命中长度和被删的节点。
 * 第 5 步换成混合模型：SSM 层的状态只在每 4 个 token 存一份，命中的前缀只能用到最近的那一份。
 */

export class PcNode {
  children = new Map<string, PcNode>();
  ref = 0;
  last = 0;
  constructor(
    public tokens: string[],
    public parent: PcNode | null,
  ) {}
}

const commonLen = (a: readonly string[], b: readonly string[]): number => {
  let n = 0;
  while (n < a.length && n < b.length && a[n] === b[n]) n++;
  return n;
};

export class RadixCache {
  root = new PcNode([], null);
  size = 0;
  clock = 0;
  /** 被删掉的叶子（图里画成虚线框），记着删掉时挂在谁下面 */
  evicted: PcNode[] = [];
  /** 画图用：上一次 request 新挂的叶子、上一次 split 切出来的下半段（Python 一侧没有这两个字段） */
  lastLeaf: PcNode | null = null;
  lastSplit: PcNode | null = null;
  constructor(public capacity: number) {}

  match(tokens: readonly string[]): { hit: number; path: PcNode[] } {
    let node = this.root;
    let n = 0;
    const path: PcNode[] = [];
    while (n < tokens.length && node.children.has(tokens[n])) {
      const child = node.children.get(tokens[n])!;
      const k = commonLen(child.tokens, tokens.slice(n));
      path.push(child);
      n += k;
      if (k < child.tokens.length) break;
      node = child;
    }
    return { hit: n, path };
  }

  split(node: PcNode, k: number): PcNode {
    const parent = node.parent!;
    const top = new PcNode(node.tokens.slice(0, k), parent);
    top.ref = node.ref;
    top.last = node.last;
    parent.children.set(top.tokens[0], top);
    node.tokens = node.tokens.slice(k);
    node.parent = top;
    top.children.set(node.tokens[0], node);
    this.lastSplit = node;
    return top;
  }

  /** 新请求：返回命中的 token 数；命中的路径和新叶子都锁住（请求结束时 release） */
  request(tokens: readonly string[]): number {
    this.clock += 1;
    this.lastLeaf = null;
    this.lastSplit = null;
    const { hit, path } = this.match(tokens);
    if (path.length > 0) {
      const k = hit - path.slice(0, -1).reduce((s, x) => s + x.tokens.length, 0);
      if (k < path[path.length - 1].tokens.length) path[path.length - 1] = this.split(path[path.length - 1], k);
    }
    for (const x of path) {
      x.ref += 1;
      x.last = this.clock;
    }
    const rest = tokens.slice(hit);
    if (rest.length > 0) {
      this.evict(rest.length);
      const parent = path.length > 0 ? path[path.length - 1] : this.root;
      const leaf = new PcNode([...rest], parent);
      leaf.ref = 1;
      leaf.last = this.clock;
      parent.children.set(rest[0], leaf);
      this.size += rest.length;
      this.lastLeaf = leaf;
    }
    return hit;
  }

  release(tokens: readonly string[]): void {
    for (const x of this.match(tokens).path) x.ref -= 1;
  }

  evict(need: number): void {
    while (this.size + need > this.capacity) {
      const leaves = this.nodes().filter((x) => x.children.size === 0 && x.ref === 0);
      if (leaves.length === 0) throw new Error('every leaf is in use');
      const leaf = leaves.reduce((m, x) => (x.last < m.last ? x : m));
      leaf.parent!.children.delete(leaf.tokens[0]);
      this.size -= leaf.tokens.length;
      this.evicted.push(leaf);
    }
  }

  /** 按层（广度优先）列出所有节点，和 Python 的 nodes() 顺序一样 */
  nodes(): PcNode[] {
    const out: PcNode[] = [];
    const todo = [...this.root.children.values()];
    while (todo.length > 0) {
      const x = todo.shift()!;
      out.push(x);
      todo.push(...x.children.values());
    }
    return out;
  }
}

export const usablePrefix = (hit: number, interval: number): number => Math.floor(hit / interval) * interval;

/** 图里的 token：系统提示 S1–S4，后面是各个请求自己的 token */
const SYS = ['S1', 'S2', 'S3', 'S4'];
export const PC_CAPACITY = 12;
/** 第 5 步：SSM 层的状态每隔几个 token 存一份 */
export const PC_INTERVAL = 4;
export const PC_REQUESTS = {
  A: [...SYS, 'a1', 'a2'],
  B: [...SYS, 'b1', 'b2', 'b3'],
  C: [...SYS, 'a1', 'a2', 'c1', 'c2'],
  D: [...SYS, 'd1', 'd2', 'd3'],
  E: [...SYS, 'a1', 'a2', 'e1'],
} as const;
export type PcName = keyof typeof PC_REQUESTS;

/** 一个节点在某一步的样子：hit 命中（直接复用），new 这一步新算的，old 没碰到的，evicted 这一步删掉的，stale 第 5 步 KV 在、状态没存的那一段 */
export type PcStatus = 'hit' | 'new' | 'old' | 'evicted' | 'stale';
export interface PcView {
  label: string;
  tokens: string[];
  status: PcStatus;
  ref: number;
  last: number;
  /** 第几行；从根往下第几个节点（depth）；从第几个 token 的位置开始（col） */
  row: number;
  depth: number;
  col: number;
  parent: string | null;
}
export interface PcFrame {
  name: PcName;
  hit: number;
  /** 混合模型能用的前缀（只有第 5 步） */
  usable: number | null;
  computed: number;
  /** 这个请求来之前、来之后缓存里的 token 数 */
  before: number;
  size: number;
  evicted: string[];
  /** 比删掉的叶子还旧、却因为引用计数大于 0 没删的叶子 */
  locked: string[];
  /** 第 2 步切开的那一条边的下半段 */
  split: string | null;
  nodes: PcView[];
}

const labelOf = (x: PcNode) => x.tokens.join(' ');

/** 先序遍历排版：第一个子节点接在父节点右边、同一行，其余的子节点各起一行；这一步删掉的叶子画在原来的位置 */
function layout(cache: RadixCache, gone: readonly PcNode[], status: (x: PcNode) => PcStatus): PcView[] {
  const out: PcView[] = [];
  let rows = 0;
  const kids = (x: PcNode) => [...x.children.values(), ...gone.filter((e) => e.parent === x)];
  const walk = (x: PcNode, row: number, depth: number, col: number, parent: string | null) => {
    out.push({ label: labelOf(x), tokens: [...x.tokens], status: status(x), ref: x.ref, last: x.last, row, depth, col, parent });
    kids(x).forEach((c, i) => walk(c, i === 0 ? row : ++rows, depth + 1, col + x.tokens.length, labelOf(x)));
  };
  kids(cache.root).forEach((c, i) => walk(c, i === 0 ? 0 : ++rows, 0, 0, null));
  return out;
}

let FRAMES: PcFrame[] | null = null;
/** 5 步：A、B、C、D 依次来，A、C 做完就 release（下一个请求来之前），B、D 一直在跑；第 5 步在混合模型上查 E，只查不插。读的是 request 之后、release 之前的树 */
export function pcFrames(): PcFrame[] {
  if (FRAMES) return FRAMES;
  const cache = new RadixCache(PC_CAPACITY);
  const frames: PcFrame[] = [];
  for (const name of ['A', 'B', 'C', 'D'] as const) {
    const tokens = PC_REQUESTS[name];
    const before = cache.size;
    const n = cache.evicted.length;
    const hit = cache.request(tokens);
    const path = new Set(cache.match(tokens).path);
    const gone = cache.evicted.slice(n);
    const oldest = Math.min(...gone.map((x) => x.last));
    const locked = gone.length === 0 ? [] : cache.nodes().filter((x) => x.children.size === 0 && x.ref > 0 && x.last < oldest);
    const status = (x: PcNode): PcStatus => (gone.includes(x) ? 'evicted' : x === cache.lastLeaf ? 'new' : path.has(x) ? 'hit' : 'old');
    frames.push({
      name,
      hit,
      usable: null,
      computed: tokens.length - hit,
      before,
      size: cache.size,
      evicted: gone.map(labelOf),
      locked: locked.map(labelOf),
      split: cache.lastSplit ? labelOf(cache.lastSplit) : null,
      nodes: layout(cache, gone, status),
    });
    if (name === 'A' || name === 'C') cache.release(tokens);
  }
  const tokens = PC_REQUESTS.E;
  const { hit, path } = cache.match(tokens);
  const usable = usablePrefix(hit, PC_INTERVAL);
  const reuse = new Set<PcNode>();
  const stale = new Set<PcNode>();
  let end = 0;
  for (const x of path) {
    end += x.tokens.length;
    (end <= usable ? reuse : stale).add(x);
  }
  frames.push({
    name: 'E',
    hit,
    usable,
    computed: tokens.length - usable,
    before: cache.size,
    size: cache.size,
    evicted: [],
    locked: [],
    split: null,
    nodes: layout(cache, [], (x) => (reuse.has(x) ? 'hit' : stale.has(x) ? 'stale' : 'old')),
  });
  FRAMES = frames;
  return frames;
}

/** 几何（viewBox 208 × 106）：根是左边的一个点，每个 token 一格（宽 20、高 14），父子节点隔 12；Y0 是第一行的中线，META 是格子下沿到小字基线的距离 */
export const PC = {
  W: 208,
  H: 106,
  ROOT_X: 7,
  X0: 16,
  CW: 20,
  CH: 14,
  GAP: 12,
  Y0: 22,
  ROW: 30,
  META: 9,
} as const;
export const pcX = (v: Pick<PcView, 'col' | 'depth'>): number => PC.X0 + v.col * PC.CW + v.depth * PC.GAP;
export const pcY = (row: number): number => PC.Y0 + row * PC.ROW;
/** 节点下面的一行小字：最后一次被用到的时间，引用计数大于 0 时加上 ×n */
export const pcMeta = (v: PcView): string => (v.ref > 0 ? `t${v.last} ×${v.ref}` : `t${v.last}`);
