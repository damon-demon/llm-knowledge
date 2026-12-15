import { lineHeightPx, shouldClamp } from '../../lib/clamp';

const MORE = '展开全文 ↓';
const LESS = '收起 ↑';

/** 按答案的实际渲染高度决定是否截断；不可见（details 折叠、面板隐藏）时不判断，等它可见后 ResizeObserver 会再触发。 */
function evaluate(answer: HTMLElement): void {
  const qi = answer.closest<HTMLElement>('.qi');
  const btn = qi?.querySelector<HTMLButtonElement>('[data-more]');
  if (!qi || !btn) return;
  if (answer.getClientRects().length === 0) return;
  const cs = getComputedStyle(answer);
  const on = shouldClamp(answer.scrollHeight, lineHeightPx(cs.lineHeight, cs.fontSize));
  if (on) {
    qi.dataset.clamp = 'on';
  } else {
    delete qi.dataset.clamp;
    delete qi.dataset.expanded;
    btn.textContent = MORE;
  }
  btn.hidden = !on;
}

export function initClamp(root: ParentNode = document): void {
  const observer = new ResizeObserver((entries) => {
    for (const e of entries) evaluate(e.target as HTMLElement);
  });
  root.querySelectorAll<HTMLElement>('.qi').forEach((qi) => {
    const answer = qi.querySelector<HTMLElement>('.answer');
    const btn = qi.querySelector<HTMLButtonElement>('[data-more]');
    if (!answer || !btn) return;
    observer.observe(answer);
    btn.addEventListener('click', () => {
      const expanded = qi.dataset.expanded === 'true';
      if (expanded) delete qi.dataset.expanded;
      else qi.dataset.expanded = 'true';
      btn.textContent = expanded ? MORE : LESS;
    });
  });
}
