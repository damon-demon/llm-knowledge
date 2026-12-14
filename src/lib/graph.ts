export interface Point {
  x: number;
  y: number;
}

const round = (v: number): number => Math.round(v * 100) / 100 || 0; // `|| 0` 把 -0 变成 0

/** n 个点均匀分布在椭圆上，从正上方开始顺时针。 */
export function starLayout(n: number, cx: number, cy: number, rx: number, ry: number = rx): Point[] {
  return Array.from({ length: n }, (_, i) => {
    const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
    return { x: round(cx + rx * Math.cos(a)), y: round(cy + ry * Math.sin(a)) };
  });
}

/** 按字符（而非 UTF-16 单元）截断，超长时以 … 结尾，总长度不超过 max。 */
export function truncate(s: string, max: number): string {
  const chars = Array.from(s);
  return chars.length <= max ? s : `${chars.slice(0, max - 1).join('')}…`;
}
