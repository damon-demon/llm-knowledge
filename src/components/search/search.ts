interface PagefindResultData {
  url: string;
  excerpt: string;
  meta: { title?: string };
}
interface PagefindModule {
  options(o: Record<string, unknown>): Promise<void>;
  init(): void;
  search(q: string): Promise<{ results: { data(): Promise<PagefindResultData> }[] }>;
}

export async function initSearch(): Promise<void> {
  const input = document.querySelector<HTMLInputElement>('[data-search-input]')!;
  const status = document.querySelector<HTMLElement>('[data-search-status]')!;
  const list = document.querySelector<HTMLOListElement>('[data-search-results]')!;
  const base = import.meta.env.BASE_URL;

  let pagefind: PagefindModule;
  try {
    pagefind = (await import(/* @vite-ignore */ `${base}pagefind/pagefind.js`)) as PagefindModule;
  } catch {
    status.textContent = '搜索索引不可用：请先运行 npm run build，再用 npm run preview 访问。';
    return;
  }
  await pagefind.options({ baseUrl: base });
  pagefind.init();

  let seq = 0;
  async function run(q: string): Promise<void> {
    const mine = ++seq;
    if (!q.trim()) {
      list.replaceChildren();
      status.textContent = '';
      return;
    }
    const res = await pagefind.search(q);
    const data = await Promise.all(res.results.slice(0, 20).map((r) => r.data()));
    if (mine !== seq) return; // 只渲染最新一次查询
    status.textContent = `${res.results.length} 条结果`;
    list.replaceChildren(
      ...data.map((d) => {
        const li = document.createElement('li');
        const a = document.createElement('a');
        a.href = d.url;
        a.textContent = d.meta.title ?? d.url;
        const p = document.createElement('p');
        p.innerHTML = d.excerpt; // Pagefind 生成的摘要（来自本站内容），含 <mark>
        li.append(a, p);
        return li;
      }),
    );
  }

  let timer: number | undefined;
  input.addEventListener('input', () => {
    window.clearTimeout(timer);
    timer = window.setTimeout(() => void run(input.value), 200);
  });

  const initial = new URL(location.href).searchParams.get('q');
  if (initial) {
    input.value = initial;
    await run(initial);
  }
}
