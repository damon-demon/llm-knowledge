const COPY = '复制代码';
const COPIED = '已复制';
const FAILED = '复制失败';

/** 自测模式下重新隐藏已揭示的步骤（和答案一样：每次切到自测都从头开始） */
function resetSteps(): void {
  document.querySelectorAll('.ac__seg[data-shown]').forEach((s) => s.removeAttribute('data-shown'));
  document.querySelectorAll<HTMLButtonElement>('[data-ac-reveal]').forEach((b) => {
    b.hidden = false;
  });
}

let watching = false;

/** AnnotatedCode 的交互：复制代码、展开 ⚠️ / 💡 说明、自测模式下逐步揭示 */
export function initAnnotatedCode(root: ParentNode = document): void {
  root.querySelectorAll<HTMLElement>('[data-ac]').forEach((fig) => {
    if (fig.dataset.acReady) return;
    fig.dataset.acReady = '1';

    const copy = fig.querySelector<HTMLButtonElement>('[data-ac-copy]');
    const status = fig.querySelector<HTMLElement>('.ac__status');
    let timer: ReturnType<typeof setTimeout> | undefined;
    copy?.addEventListener('click', async () => {
      let result = COPIED;
      try {
        await navigator.clipboard.writeText(fig.dataset.acCode ?? '');
      } catch {
        result = FAILED;
      }
      copy.textContent = result;
      if (status) status.textContent = result;
      clearTimeout(timer);
      timer = setTimeout(() => {
        copy.textContent = COPY;
        if (status) status.textContent = '';
      }, 1500);
    });

    fig.querySelectorAll<HTMLButtonElement>('[data-ac-mark]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const note = document.getElementById(btn.getAttribute('aria-controls') ?? '');
        if (!note) return;
        const open = btn.getAttribute('aria-expanded') === 'true';
        btn.setAttribute('aria-expanded', String(!open));
        note.hidden = open;
      });
    });

    fig.querySelectorAll<HTMLButtonElement>('[data-ac-reveal]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const seg = document.getElementById(btn.getAttribute('aria-controls') ?? '');
        seg?.setAttribute('data-shown', '');
        btn.hidden = true;
        // 按钮隐藏后焦点会丢，移到刚揭示的这一步
        seg?.focus();
      });
    });
  });

  if (!watching) {
    watching = true;
    new MutationObserver(() => {
      if (document.documentElement.dataset.mode === 'test') resetSteps();
    }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-mode'] });
  }
}
