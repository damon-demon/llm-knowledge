import { createDeck, matchesFilter, type Deck } from '../../lib/quiz';

export function initRandom(root: HTMLElement, pool: HTMLElement): void {
  const $ = <T extends HTMLElement>(sel: string): T => root.querySelector<T>(sel)!;
  const setup = $('[data-rand-setup]');
  const empty = $('[data-rand-empty]');
  const stage = $('[data-rand-stage]');
  const progress = $('[data-rand-progress]');
  const slot = $('[data-rand-slot]');
  const done = $('[data-rand-done]');
  const checked = (name: string): string[] =>
    [...root.querySelectorAll<HTMLInputElement>(`input[name="${name}"]:checked`)].map((i) => i.value);

  let deck: Deck<HTMLElement> | null = null;

  function show(el: HTMLElement): void {
    const clone = el.cloneNode(true) as HTMLElement;
    clone.hidden = false;
    // 随机模式揭晓后始终显示全文：去掉题库里的截断状态和展开按钮
    delete clone.dataset.clamp;
    delete clone.dataset.expanded;
    clone.querySelector('[data-more]')?.remove();
    // 随机模式的答案不受阅读/自测开关控制，始终先折叠
    clone.querySelectorAll('details').forEach((d) => {
      d.removeAttribute('data-reveal');
      d.open = false;
    });
    slot.replaceChildren(clone);
    progress.textContent = `${deck!.position} / ${deck!.total}`;
  }

  function advance(): void {
    const el = deck?.next() ?? null;
    if (!el) {
      stage.hidden = true;
      done.hidden = false;
      return;
    }
    show(el);
  }

  function start(): void {
    const filter = { modules: checked('rand-module'), types: checked('rand-type') };
    const items = [...pool.querySelectorAll<HTMLElement>('.qi')].filter((el) =>
      matchesFilter({ moduleId: el.dataset.module!, type: el.dataset.type!, text: '' }, filter),
    );
    if (items.length === 0) {
      empty.hidden = false;
      return;
    }
    empty.hidden = true;
    deck = createDeck(items);
    setup.hidden = true;
    done.hidden = true;
    stage.hidden = false;
    advance();
  }

  $('[data-rand-start]').addEventListener('click', start);
  $('[data-rand-next]').addEventListener('click', advance);
  $('[data-rand-reveal]').addEventListener('click', () => {
    slot.querySelectorAll('details').forEach((d) => {
      d.open = true;
    });
  });
  $('[data-rand-restart]').addEventListener('click', () => {
    done.hidden = true;
    setup.hidden = false;
  });
}
