import type { ReactNode } from 'react';

interface Props {
  /** SVG 坐标系的宽、高（viewBox），实际显示宽度跟随容器 */
  width: number;
  height: number;
  /** 读屏用的图片说明 */
  label: string;
  /** true 时外面加一层带点阵背景的边框（单独成图时用）；放进 Compare 面板时用 false */
  framed?: boolean;
  children: ReactNode;
}

/** 点阵画板：所有 SVG 图的外壳 */
export function Board({ width, height, label, framed = true, children }: Props) {
  const svg = (
    <svg className="viz-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label}>
      {children}
    </svg>
  );
  return framed ? <div className="viz-board">{svg}</div> : svg;
}
