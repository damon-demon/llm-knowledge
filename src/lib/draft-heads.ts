/**
 * medusa-eagle-mtp 页 Compare 面板的数据和几何（示意）：同一个目标模型上一轮在位置 t+1 写出「很」，
 * 四种做法给位置 t+2、t+3 出草稿。独立草稿模型、EAGLE、MTP 各出一条链；Medusa 的两个头各取前 2 名，组合成一棵候选树。
 * Medusa 每个头只取前 2 名（论文附录 C 画的稀疏树有 64 个节点，见页面）。
 */
export type DhKind = 'draft' | 'medusa' | 'eagle' | 'mtp';
export const DH_KINDS: DhKind[] = ['draft', 'medusa', 'eagle', 'mtp'];

/** 目标模型上一轮写出的 token（位置 t+1） */
export const DH_TARGET = '很';
/** 位置 t+2、t+3 的候选，按草稿给的概率从大到小；一条链的做法只取第一个 */
export const DH_TOP: string[][] = [
  ['好', '热'],
  ['，', '啊'],
];

export interface DhSpec {
  /** 每个草稿位置一个框，框里的字 */
  boxes: [string, string];
  /** 草稿读不读目标模型在位置 t 的隐状态 */
  hidden: boolean;
  /** 第一步草稿读不读目标模型写出的 token（位置 t+1） */
  token: boolean;
  /** 位置 t+3 的草稿读不读位置 t+2 的草稿（草稿是不是自回归） */
  chain: boolean;
  /** 两个框之间传的向量（EAGLE 的特征、MTP 的隐状态）；没有就是 null */
  carry: string | null;
  /** 每个草稿位置的候选数 */
  sizes: number[];
}

export const DH_SPEC: Record<DhKind, DhSpec> = {
  draft: { boxes: ['小模型', '小模型'], hidden: false, token: true, chain: true, carry: null, sizes: [1, 1] },
  medusa: { boxes: ['头 1', '头 2'], hidden: true, token: false, chain: false, carry: null, sizes: [2, 2] },
  eagle: { boxes: ['草稿层', '草稿层'], hidden: true, token: true, chain: true, carry: '特征', sizes: [1, 1] },
  mtp: { boxes: ['模块 1', '模块 2'], hidden: true, token: true, chain: true, carry: '隐状态', sizes: [1, 1] },
};

/**
 * 候选树：sizes[d] 是第 d 层每个节点的孩子数（Medusa 第 d + 1 个头取前 sizes[d] 名），各层的候选两两组合。
 * 节点按层编号（同一层里按父节点、再按名次），返回每个节点的父节点；-1 是树根，也就是目标模型写出的 token。
 */
export function candidateTree(sizes: number[]): number[] {
  const parents: number[] = [];
  let level = [-1];
  for (const s of sizes) {
    const next: number[] = [];
    for (const p of level) {
      for (let c = 0; c < s; c++) {
        next.push(parents.length);
        parents.push(p);
      }
    }
    level = next;
  }
  return parents;
}

/** 树的节点数和路径数（路径数就是叶子数：不是任何节点的父节点） */
export function treeStats(parents: number[]): { nodes: number; paths: number } {
  const inner = new Set(parents.filter((p) => p >= 0));
  return { nodes: parents.length, paths: parents.length - inner.size };
}

/** 一轮里草稿要串行跑几次：自回归的每个位置一次，不自回归的（Medusa 的头）一次全出 */
export const dhPasses = (k: DhKind): number => (DH_SPEC[k].chain ? DH_SPEC[k].sizes.length : 1);

/** 草稿读什么，读数里的字 */
export function dhInput(k: DhKind): string {
  const s = DH_SPEC[k];
  if (s.hidden && s.token) return '隐状态和 token';
  return s.hidden ? '隐状态' : 'token';
}

/** 面板几何（SVG 坐标）：三列是位置 t+1、t+2、t+3 */
export const DH = {
  W: 300,
  H: 150,
  /** 三列的中心 x */
  COLS: [50, 150, 250],
  POS_Y: 9,
  /** token 框：一条链时一个，Medusa 的候选两个叠起来 */
  TOK_W: 30,
  TOK_H: 18,
  TOK_Y: 13,
  CAND_H: 16,
  CAND_Y: [13, 33],
  /** 草稿的框 */
  BOX_W: 72,
  BOX_H: 24,
  BOX_Y: 64,
  /** 隐状态的小框坐在目标模型的上沿 */
  PORT_W: 48,
  PORT_H: 16,
  PORT_Y: 104,
  BUS_Y: 112,
  TGT_X: 8,
  TGT_Y: 120,
  TGT_W: 284,
  TGT_H: 24,
} as const;

/** 草稿 token 框的底边 y：一条链是一个框的底，Medusa 是两个候选叠起来的底 */
export const dhTokBottom = (k: DhKind): number => (DH_SPEC[k].sizes[0] > 1 ? DH.CAND_Y[1] + DH.CAND_H : DH.TOK_Y + DH.TOK_H);
