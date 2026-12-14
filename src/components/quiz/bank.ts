import { matchesFilter } from '../../lib/quiz';

export function initBank(root: HTMLElement): void {
  const moduleSel = root.querySelector<HTMLSelectElement>('[data-bank-module]')!;
  const search = root.querySelector<HTMLInputElement>('[data-bank-search]')!;
  const count = root.querySelector<HTMLElement>('[data-bank-count]')!;
  const items = [...root.querySelectorAll<HTMLElement>('.qi')];
  const groups = [...root.querySelectorAll<HTMLElement>('[data-bank-group]')];

  const apply = (): void => {
    const filter = { modules: moduleSel.value ? [moduleSel.value] : [], query: search.value };
    let shown = 0;
    for (const el of items) {
      const ok = matchesFilter({ moduleId: el.dataset.module!, type: el.dataset.type!, text: el.dataset.text! }, filter);
      el.hidden = !ok;
      if (ok) shown++;
    }
    for (const g of groups) g.hidden = g.querySelector('.qi:not([hidden])') === null;
    count.textContent = String(shown);
  };

  moduleSel.addEventListener('change', apply);
  search.addEventListener('input', apply);
  apply();
}
