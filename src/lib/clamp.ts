/** 内容高度（不含 padding / border）超过 lines + 1 行才截断，避免"展开"后只多出一行；留 1px 容差吸收亚像素取整。测量无效（0 / NaN）时不截断。 */
export function shouldClamp(contentHeight: number, lineHeight: number, lines = 3): boolean {
  if (!(contentHeight > 0) || !(lineHeight > 0)) return false;
  return contentHeight - lineHeight * (lines + 1) > 1;
}

/** 把 getComputedStyle 的 line-height 换算成像素："25.5px" 直接用；"1.5" 乘字号；"normal" 用 fallback 倍数。 */
export function lineHeightPx(lineHeight: string, fontSize: string, fallback = 1.7): number {
  const lh = parseFloat(lineHeight);
  if (lineHeight.trim().endsWith('px') && lh > 0) return lh;
  const fs = parseFloat(fontSize);
  return (lh > 0 ? lh : fallback) * fs;
}
