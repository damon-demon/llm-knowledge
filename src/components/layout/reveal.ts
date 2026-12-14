export type Mode = 'read' | 'test';
const MODE_KEY = 'llmk:mode';

export function getMode(): Mode {
  return document.documentElement.dataset.mode === 'test' ? 'test' : 'read';
}

/** 阅读模式展开、自测模式折叠所有 details[data-reveal]，并同步开关按钮状态。 */
export function applyMode(mode: Mode): void {
  document.documentElement.dataset.mode = mode;
  document.querySelectorAll<HTMLDetailsElement>('details[data-reveal]').forEach((d) => {
    d.open = mode === 'read';
  });
  document.querySelectorAll<HTMLElement>('[data-mode-btn]').forEach((b) => {
    b.setAttribute('aria-pressed', String(b.dataset.modeBtn === mode));
  });
}

export function setMode(mode: Mode): void {
  try {
    localStorage.setItem(MODE_KEY, mode);
  } catch {
    /* 隐私模式下忽略 */
  }
  applyMode(mode);
}

export function initReveal(): void {
  applyMode(getMode());
  document.querySelectorAll<HTMLElement>('[data-mode-btn]').forEach((b) => {
    b.addEventListener('click', () => setMode(b.dataset.modeBtn === 'test' ? 'test' : 'read'));
  });
}
