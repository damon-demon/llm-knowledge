/** 联动高亮的事件：鼠标移入 / 移出某个 key，点按（触屏）某个 key，或清除 */
export type HighlightEvent = { type: 'enter' | 'leave' | 'tap'; key: string } | { type: 'clear' };

/** 给定当前高亮的 key 和一个事件，返回新的 key（null 表示没有高亮） */
export function nextHighlight(active: string | null, e: HighlightEvent): string | null {
  switch (e.type) {
    case 'enter':
      return e.key;
    case 'leave':
      return active === e.key ? null : active;
    case 'tap':
      return active === e.key ? null : e.key;
    case 'clear':
      return null;
  }
}
