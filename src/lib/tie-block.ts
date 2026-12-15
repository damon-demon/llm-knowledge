/**
 * weight-tying「图示」：不共享和共享两种写法的方框图，以及 Llama 3.2 1B 的参数构成条。
 * 共享时输出矩阵就是 W_Eᵀ，不再单独占参数；不共享时同一个配置多出 V·d 个参数。
 */
import { LLAMA32_1B, countParams, type ModelConfig } from './param-count';

export type TieKind = 'untied' | 'tied';

export const TIE_NAME: Record<TieKind, string> = { untied: '不共享', tied: '共享' };

/** 图里用的配置：Llama 3.2 1B 本来就是共享的；「不共享」是同一个配置把 tied 改成 false */
export const tieConfig = (kind: TieKind): ModelConfig => ({ ...LLAMA32_1B, tied: kind === 'tied' });

export interface BarSeg {
  key: 'we' | 'wu' | 'layers';
  label: string;
  params: number;
  /** 起点和宽度（像素） */
  x: number;
  w: number;
}

/** 方框图和参数条的几何（SVG 坐标，y 向下，输入在底部） */
export const TB = {
  W: 240,
  H: 196,
  CX: 110,
  BW: 116,
  /** 输出矩阵、各层、输入嵌入三个方块的顶边 y 和高 */
  WU_Y: 24,
  WU_H: 22,
  LAYERS_Y: 76,
  LAYERS_H: 36,
  WE_Y: 142,
  WE_H: 22,
  /** 共享时右边那条「同一个矩阵」的连线的 x */
  TIE_X: 186,
  /** 参数条 */
  BAR_W: 240,
  BAR_H: 58,
  BAR_X0: 8,
  BAR_X1: 232,
  BAR_Y: 20,
  BAR_T: 14,
} as const;

/** 参数条的三段：W_E、W_U（共享时没有）、其余所有层；宽度正比于参数量，保留 2 位小数 */
export function barSegments(kind: TieKind): BarSeg[] {
  const c = tieConfig(kind);
  const p = countParams(c);
  const vd = c.vocab * c.d;
  const parts: Omit<BarSeg, 'x' | 'w'>[] = [
    { key: 'we', label: 'W_E', params: vd },
    ...(kind === 'untied' ? [{ key: 'wu' as const, label: 'W_U', params: vd }] : []),
    { key: 'layers', label: '各层', params: p.total - vd * (kind === 'untied' ? 2 : 1) },
  ];
  const span = TB.BAR_X1 - TB.BAR_X0;
  let x = TB.BAR_X0;
  return parts.map((s) => {
    const w = Number(((s.params / p.total) * span).toFixed(2));
    const seg = { ...s, x: Number(x.toFixed(2)), w };
    x += w;
    return seg;
  });
}
