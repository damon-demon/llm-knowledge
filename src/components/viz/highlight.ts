import { nextHighlight, type HighlightEvent } from '../../lib/highlight';

/**
 * 全页共用一个"当前高亮的 key"：代码行（@hl 标注）、图里的元素、维度表的单元格只要写了同一个 data-hl，就一起高亮。
 * 电脑上鼠标悬停，触屏上点按（再点一次或点空白处取消）。点在按钮、链接上不触发。
 * 高亮的元素加 data-hl-on，<html> 加 data-hl-active；样式见 src/styles/viz.css。
 */
let active: string | null = null;
let bound = false;

function apply(next: string | null): void {
  if (next === active) return;
  active = next;
  document.querySelectorAll('[data-hl-on]').forEach((el) => el.removeAttribute('data-hl-on'));
  if (next) document.querySelectorAll(`[data-hl="${CSS.escape(next)}"]`).forEach((el) => el.setAttribute('data-hl-on', ''));
  document.documentElement.toggleAttribute('data-hl-active', next !== null);
}

function send(e: HighlightEvent): void {
  apply(nextHighlight(active, e));
}

function keyOf(target: EventTarget | null): string | null {
  if (!(target instanceof Element)) return null;
  return target.closest('[data-hl]')?.getAttribute('data-hl') ?? null;
}

export function initHighlight(): void {
  if (bound) return;
  bound = true;
  document.addEventListener('pointerover', (e) => {
    if (e.pointerType !== 'mouse') return;
    const key = keyOf(e.target);
    if (key) send({ type: 'enter', key });
  });
  document.addEventListener('pointerout', (e) => {
    if (e.pointerType !== 'mouse') return;
    const key = keyOf(e.target);
    if (key && keyOf(e.relatedTarget) !== key) send({ type: 'leave', key });
  });
  document.addEventListener('click', (e) => {
    // 鼠标已经靠悬停处理；键盘触发的 click 的 pointerType 是 ''
    if (!(e instanceof PointerEvent) || e.pointerType === 'mouse' || e.pointerType === '') return;
    if (e.target instanceof Element && e.target.closest('button, a, input, summary')) return;
    const key = keyOf(e.target);
    send(key ? { type: 'tap', key } : { type: 'clear' });
  });
}
