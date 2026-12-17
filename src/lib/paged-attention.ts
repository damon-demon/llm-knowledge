/**
 * paged-attention「图示」：同一批序列的 KV cache 放进 32 个槽（8 块 × 4 槽）的三种做法。
 * 请求 A：提示 4 个 token，生成 3 个；请求 2：提示 6 个 token，并行采样出两个序列 B、C，各生成 1 个。三个序列都停在 7 个 token。
 * 连续：每个序列按最大长度 10 预留一段连续的槽（B、C 各存一份提示），没用上的是内部碎片，最后剩下的 2 个槽放不下下一个请求，是外部碎片。
 * 分页：块长 4，按需一块一块地分（空闲块按编号从小到大取），B、C 各存一份提示。
 * 分页 + 写时复制：C 从 B fork 出来，共用 B 的块、引用计数加 1；谁先往引用计数大于 1、还没填满的块里写，谁就先复制一份再写。
 * 和 solutions/inference/paged_attention.py 的 BlockAllocator 走同一串事件，块表一样。示意：块长、最大长度和槽数都取得很小。
 */

export type PkvKind = 'contiguous' | 'paged' | 'cow';
export const PKV_KINDS: readonly PkvKind[] = ['contiguous', 'paged', 'cow'];
export type Seq = 'A' | 'B' | 'C';
const SEQS: readonly Seq[] = ['A', 'B', 'C'];

/** 块长（每块几个 token）、物理块数、连续做法里每个序列预留的最大长度 */
export const PKV_BLOCK = 4;
export const PKV_BLOCKS = 8;
export const PKV_MAX_LEN = 10;
/** 两个请求的提示长度；三个序列最后都是 7 个 token */
export const PKV_PROMPT_A = 4;
export const PKV_PROMPT_2 = 6;
export const PKV_LEN = 7;

export interface Allocation {
  /** 每个序列的块表：第 j 个逻辑块放在哪个物理块 */
  tables: Record<Seq, number[]>;
  lens: Record<Seq, number>;
  /** 每个物理块的引用计数，0 是空闲 */
  ref: number[];
  /** 写时复制：[从哪个物理块, 复制到哪个物理块] */
  copies: [number, number][];
}

/**
 * 按 paged_attention.py 的顺序走一遍：先 prefill A，再 prefill B；share 时 C 从 B fork，否则 C 自己 prefill 一份同样的提示；
 * 然后 decode：A、B、C 各生成 1 个 token，A 再生成 2 个。
 */
export function allocate(share: boolean): Allocation {
  const free = Array.from({ length: PKV_BLOCKS }, (_, b) => b);
  const ref = new Array<number>(PKV_BLOCKS).fill(0);
  const tables = {} as Record<Seq, number[]>;
  const lens = {} as Record<Seq, number>;
  const copies: [number, number][] = [];
  const take = (): number => {
    const b = free.shift();
    if (b === undefined) throw new Error('out of blocks');
    ref[b] = 1;
    return b;
  };
  const prefill = (s: Seq, n: number) => {
    tables[s] = Array.from({ length: Math.ceil(n / PKV_BLOCK) }, take);
    lens[s] = n;
  };
  const fork = (parent: Seq, child: Seq) => {
    tables[child] = [...tables[parent]];
    lens[child] = lens[parent];
    for (const b of tables[child]) ref[b] += 1;
  };
  const append = (s: Seq) => {
    const t = tables[s];
    if (lens[s] % PKV_BLOCK === 0) t.push(take());
    else {
      const last = t[t.length - 1];
      if (ref[last] > 1) {
        const b = take();
        ref[last] -= 1;
        copies.push([last, b]);
        t[t.length - 1] = b;
      }
    }
    lens[s] += 1;
  };
  prefill('A', PKV_PROMPT_A);
  prefill('B', PKV_PROMPT_2);
  if (share) fork('B', 'C');
  else prefill('C', PKV_PROMPT_2);
  for (const s of SEQS) append(s);
  append('A');
  append('A');
  return { tables, lens, ref, copies };
}

/** 一个槽：a 请求 A 的 token、r2 请求 2（B 或 C）的 token、shared 多个序列共用的块、copy 写时复制出来的块、waste 内部碎片、ext 外部碎片、free 空闲块 */
export type PkvCell = 'a' | 'r2' | 'shared' | 'copy' | 'waste' | 'ext' | 'free';
export interface Slot {
  kind: PkvCell;
  /** 格子里写的数：这个 token 在自己序列里的位置；空槽是空串 */
  text: string;
}

/** 8 行 × 4 列：第 r 行是物理块 r（连续做法里是槽 4r 到 4r + 3） */
export function pkvCells(kind: PkvKind): Slot[][] {
  const rows: Slot[][] = Array.from({ length: PKV_BLOCKS }, () => Array.from({ length: PKV_BLOCK }, () => ({ kind: 'free' as PkvCell, text: '' })));
  if (kind === 'contiguous') {
    SEQS.forEach((s, n) => {
      for (let p = 0; p < PKV_MAX_LEN; p++) {
        const i = n * PKV_MAX_LEN + p;
        rows[Math.floor(i / PKV_BLOCK)][i % PKV_BLOCK] = p < PKV_LEN ? { kind: s === 'A' ? 'a' : 'r2', text: String(p) } : { kind: 'waste', text: '' };
      }
    });
    for (let i = SEQS.length * PKV_MAX_LEN; i < PKV_BLOCKS * PKV_BLOCK; i++) rows[Math.floor(i / PKV_BLOCK)][i % PKV_BLOCK] = { kind: 'ext', text: '' };
    return rows;
  }
  const a = allocate(kind === 'cow');
  const copied = new Set(a.copies.map(([, to]) => to));
  for (const s of SEQS) {
    a.tables[s].forEach((b, j) => {
      const own: PkvCell = a.ref[b] > 1 ? 'shared' : copied.has(b) ? 'copy' : s === 'A' ? 'a' : 'r2';
      for (let o = 0; o < PKV_BLOCK; o++) {
        const p = j * PKV_BLOCK + o;
        rows[b][o] = p < a.lens[s] ? { kind: own, text: String(p) } : { kind: 'waste', text: '' };
      }
    });
  }
  return rows;
}

const tally = (kind: PkvKind, pick: (c: Slot) => boolean) => pkvCells(kind).flat().filter(pick).length;

/** 存了 KV 的槽（共用的块只算一次） */
export const kvSlots = (kind: PkvKind): number => tally(kind, (c) => c.text !== '');
/** 浪费的槽：internal 是分给了序列却没用上的，external 是谁都用不上的空隙 */
export const wasted = (kind: PkvKind) => ({ internal: tally(kind, (c) => c.kind === 'waste'), external: tally(kind, (c) => c.kind === 'ext') });
export const freeBlocks = (kind: PkvKind): number => pkvCells(kind).filter((row) => row.every((c) => c.kind === 'free')).length;

/** 请求 2 的提示（6 个 token）占了几个槽：B、C 各存一份是 12，共用整块以后少掉共用的那块 */
export function promptSlots(kind: PkvKind): number {
  if (kind === 'contiguous') return 2 * PKV_PROMPT_2;
  const a = allocate(kind === 'cow');
  const slots = new Set<string>();
  for (const s of ['B', 'C'] as const) for (let p = 0; p < PKV_PROMPT_2; p++) slots.add(`${a.tables[s][Math.floor(p / PKV_BLOCK)]}-${p % PKV_BLOCK}`);
  return slots.size;
}

/** 右边每一行的说明：分页时是这个物理块放的是谁的第几个逻辑块 */
export function blockNotes(kind: PkvKind): string[] {
  if (kind === 'contiguous') {
    const notes = new Array<string>(PKV_BLOCKS).fill('');
    SEQS.forEach((s, n) => {
      notes[Math.floor((n * PKV_MAX_LEN) / PKV_BLOCK)] = `${s} 预留 ${PKV_MAX_LEN} 槽`;
    });
    notes[PKV_BLOCKS - 1] = `剩 ${PKV_BLOCKS * PKV_BLOCK - SEQS.length * PKV_MAX_LEN} 槽`;
    return notes;
  }
  const a = allocate(kind === 'cow');
  const copied = new Set(a.copies.map(([, to]) => to));
  return Array.from({ length: PKV_BLOCKS }, (_, b) => {
    const owners = SEQS.filter((s) => a.tables[s].includes(b));
    if (owners.length === 0) return '空闲';
    const j = a.tables[owners[0]].indexOf(b);
    return `${owners.join('、')} 块 ${j}${a.ref[b] > 1 ? ` ×${a.ref[b]}` : ''}${copied.has(b) ? '（复制）' : ''}`;
  });
}

/** 行左边的名字：分页时是物理块号，连续时是这一行第一个槽的编号 */
export const rowLabel = (kind: PkvKind, r: number): string => (kind === 'contiguous' ? `槽 ${r * PKV_BLOCK}` : `块 ${r}`);

/** 几何（viewBox 200 × 170）：左边行名右对齐在 X0 − 4，4 列格子，右边从 NOTE_X 起写这一行放的是什么 */
export const PKV = {
  W: 200,
  H: 170,
  X0: 36,
  Y0: 24,
  CW: 20,
  CH: 15,
  G: 2,
  RG: 3,
  HEAD_Y: 16,
  NOTE_X: 128,
} as const;
export const pkvX = (o: number): number => PKV.X0 + o * (PKV.CW + PKV.G);
export const pkvY = (r: number): number => PKV.Y0 + r * (PKV.CH + PKV.RG);
