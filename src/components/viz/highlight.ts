import { nextHighlight, type HighlightEvent } from '../../lib/highlight';

/**
 * 全页共用一个"当前高亮的 key"：代码行（@hl 标注）、图里的元素、维度表的单元格只要写了同一个 data-hl，就一起高亮。
 * 电脑上鼠标悬停，触屏上点按（再点一次或点空白处取消）。点在按钮、链接上不触发。
 * 高亮的元素加 data-hl-on，<html> 加 data-hl-active；样式见 src/styles/viz.css。
 */
let active: string | null = null;
let bound = false;
/** 最近一次 pointerdown 的类型；Safari 的 click 不是 PointerEvent，要靠它判断是不是触屏 */
let lastPointerType = '';

function mark(key: string): void {
  document.querySelectorAll(`[data-hl="${CSS.escape(key)}"]`).forEach((el) => el.setAttribute('data-hl-on', ''));
}

function apply(next: string | null): void {
  if (next === active) return;
  active = next;
  document.querySelectorAll('[data-hl-on]').forEach((el) => el.removeAttribute('data-hl-on'));
  if (next) mark(next);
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
  // React 岛重新渲染或水合后会出现新的 [data-hl] 元素：高亮中的 key 也要补上 data-hl-on。
  // 已有元素的 data-hl 被改掉（比如 FsdpStepper 的色条随步骤换 key）时，也要按新值重新判断亮不亮。
  // 回调只写 data-hl-on，而监听的属性只有 data-hl，所以不会循环。
  new MutationObserver((records) => {
    for (const r of records) {
      if (r.type === 'attributes' && r.target instanceof Element) {
        r.target.toggleAttribute('data-hl-on', active !== null && r.target.getAttribute('data-hl') === active);
      }
    }
    if (active !== null) mark(active);
  }).observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['data-hl'] });
  document.addEventListener(
    'pointerdown',
    (e) => {
      lastPointerType = e.pointerType;
    },
    { capture: true, passive: true },
  );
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
    // 鼠标靠悬停处理；键盘触发的 click 的 detail 是 0，也没有前置 pointerdown。
    // Safari 的 click 不是 PointerEvent，所以用最近一次 pointerdown 的类型兜底
    const type = (e instanceof PointerEvent && e.pointerType) || lastPointerType;
    lastPointerType = '';
    if (e.detail === 0 || type === '' || type === 'mouse') return;
    if (e.target instanceof Element && e.target.closest('button, a, input, summary')) return;
    const key = keyOf(e.target);
    send(key ? { type: 'tap', key } : { type: 'clear' });
  });
}
