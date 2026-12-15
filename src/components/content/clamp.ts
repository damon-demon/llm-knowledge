import { lineHeightPx, shouldClamp } from '../../lib/clamp';

const MORE = '展开全文 ↓';
const LESS = '收起 ↑';

interface Target {
  qi: HTMLElement;
  btn: HTMLButtonElement;
}

/**
 * 观察永不截断的 .answer__body，按它的内容高度决定是否截断 .answer。
 * 回调分两段：先只读（量高度），再只写（改属性），避免读写交错和 ResizeObserver 循环报错。
 * 高度为 0 说明不可见（details 折叠、面板隐藏），保持原状，可见后 ResizeObserver 会再触发。
 */
export function initClamp(root: ParentNode = document): void {
  const targets = new Map<Element, Target>();

  const observer = new ResizeObserver((entries) => {
    const decisions: Array<{ t: Target; on: boolean }> = [];
    for (const entry of entries) {
      const t = targets.get(entry.target);
      const height = entry.contentRect.height;
      if (!t || height === 0) continue;
      const cs = getComputedStyle(entry.target);
      decisions.push({ t, on: shouldClamp(height, lineHeightPx(cs.lineHeight, cs.fontSize)) });
    }
    for (const { t, on } of decisions) {
      if (on) {
        t.qi.dataset.clamp = 'on';
      } else {
        delete t.qi.dataset.clamp;
        delete t.qi.dataset.expanded;
        t.btn.textContent = MORE;
        t.btn.setAttribute('aria-expanded', 'false');
      }
      t.btn.hidden = !on;
    }
  });

  root.querySelectorAll<HTMLElement>('.qi').forEach((qi) => {
    const body = qi.querySelector<HTMLElement>('.answer__body');
    const btn = qi.querySelector<HTMLButtonElement>('[data-more]');
    if (!body || !btn) return;
    targets.set(body, { qi, btn });
    observer.observe(body);
    btn.addEventListener('click', () => {
      const expanded = qi.dataset.expanded === 'true';
      if (expanded) delete qi.dataset.expanded;
      else qi.dataset.expanded = 'true';
      btn.textContent = expanded ? MORE : LESS;
      btn.setAttribute('aria-expanded', String(!expanded));
    });
  });
}
