/** n 个点均匀铺在 [x0, x1] 上：把区间等分成 n 格，取每格的中心 */
export function spread(n: number, x0: number, x1: number): number[] {
  return Array.from({ length: n }, (_, i) => x0 + ((x1 - x0) * (i + 0.5)) / n);
}

/** 共 heads 个 query head、分 groups 组时，第 h 个 head 属于哪一组（相邻的 heads/groups 个 head 一组） */
export function groupOf(h: number, heads: number, groups: number): number {
  return Math.floor((h * groups) / heads);
}

const r2 = (n: number) => Number(n.toFixed(2));

export interface ArrowHead {
  /** <polygon points> 用的三个顶点 */
  points: string;
  /** 箭头底边中点：线段画到这里为止，避免线头从箭尖穿出 */
  base: { x: number; y: number };
}

/** 从 (x1, y1) 指向 (x2, y2) 的线段，在终点处的三角形箭头 */
export function arrowHead(x1: number, y1: number, x2: number, y2: number, size = 7): ArrowHead {
  const len = Math.hypot(x2 - x1, y2 - y1) || 1;
  const ux = (x2 - x1) / len;
  const uy = (y2 - y1) / len;
  const bx = x2 - ux * size;
  const by = y2 - uy * size;
  const px = -uy * size * 0.5;
  const py = ux * size * 0.5;
  return {
    points: `${r2(x2)},${r2(y2)} ${r2(bx + px)},${r2(by + py)} ${r2(bx - px)},${r2(by - py)}`,
    base: { x: r2(bx), y: r2(by) },
  };
}

/** HeadShare 图的固定几何（SVG 坐标）：宽、留白、query head 半径与圆心 y、KV 方块顶边 y 与边长、高 */
export const HS = { W: 200, PAD: 14, R: 6, QY: 14, KY: 64, KS: 12, H: 80 } as const;

export interface HeadShareShape {
  /** 每个 query head 的圆心 x */
  qs: number[];
  /** 每个 query head 的连线：从圆心 x 连到 KV（或 latent 上某点）的 x */
  links: { from: number; to: number }[];
  /** 每个 KV 方块的中心 x；MLA 只有一个（所有 head 共享的解耦 RoPE key） */
  kvs: number[];
  /** MLA 的低秩 latent 条；其他变体为 null */
  latent: { x: number; w: number } | null;
}

/** query head → KV 的连线布局。kv 是 KV head 个数（必须整除 heads），或 'latent'（MLA） */
export function headShareLayout(heads: number, kv: number | 'latent'): HeadShareShape {
  if (!Number.isInteger(heads) || heads < 1) throw new Error(`HeadShare: heads must be a positive integer, got ${heads}`);
  const qs = spread(heads, HS.PAD, HS.W - HS.PAD);
  if (kv === 'latent') {
    const x0 = HS.W * 0.28;
    const x1 = HS.W * 0.66;
    return {
      qs,
      links: qs.map((x, h) => ({ from: x, to: x0 + ((x1 - x0) * (h + 0.5)) / heads })),
      kvs: [x1 + 10 + HS.KS / 2],
      latent: { x: x0, w: x1 - x0 },
    };
  }
  if (!Number.isInteger(kv) || kv < 1 || heads % kv !== 0) {
    throw new Error(`HeadShare: kv must be a positive integer that divides heads (heads=${heads}, kv=${kv})`);
  }
  const kvs = Array.from({ length: kv }, (_, j) => {
    const members = qs.filter((_, h) => groupOf(h, heads, kv) === j);
    return members.reduce((s, x) => s + x, 0) / members.length;
  });
  return { qs, links: qs.map((x, h) => ({ from: x, to: kvs[groupOf(h, heads, kv)] })), kvs, latent: null };
}

/** 把步号限制在 [0, total - 1] */
export function clampStep(step: number, total: number): number {
  return Math.min(Math.max(step, 0), Math.max(total - 1, 0));
}
