import { expect, test } from '@playwright/test';

test('every page renders without errors', async ({ page, baseURL }, testInfo) => {
  test.setTimeout(180_000);
  const start = new URL(baseURL!);
  const queue: string[] = [start.pathname];
  const seen = new Set<string>();
  const errors: string[] = [];

  page.on('pageerror', (e) => errors.push(`${page.url()} pageerror: ${e.message}`));
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(`${page.url()} console: ${m.text()}`);
  });

  while (queue.length > 0) {
    const path = queue.shift()!;
    if (seen.has(path)) continue;
    seen.add(path);

    const res = await page.goto(new URL(path, start.origin).href);
    expect(res?.status(), path).toBe(200);
    expect(await page.locator('.katex-error').count(), `${path} KaTeX 渲染错误`).toBe(0);

    if (testInfo.project.name === 'mobile') {
      // isMobile 时 Chromium 会缩小页面来放下溢出的内容，window.innerWidth 跟着变大，不能用来判断溢出
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      expect(overflow, `${path} 横向溢出 ${overflow}px`).toBeLessThanOrEqual(1);
    } else {
      // 电脑上 Compare 的维度表不能横向滚动：单元格写短，细节写进表下的图注
      const wide = await page.$$eval('.cmp__table-wrap', (els) => els.map((el) => el.scrollWidth - el.clientWidth));
      for (const w of wide) expect(w, `${path} 维度表横向溢出 ${w}px`).toBeLessThanOrEqual(1);
    }

    const hrefs = await page.$$eval('a[href]', (as) => as.map((a) => new URL(a.getAttribute('href')!, document.baseURI).href));
    for (const h of hrefs) {
      const u = new URL(h);
      if (u.origin !== start.origin || !u.pathname.startsWith(start.pathname)) continue;
      if (u.pathname.includes('/pagefind/')) continue;
      if (!seen.has(u.pathname)) queue.push(u.pathname);
    }
  }

  // 首页、题库、搜索、transformer、coding、详解页 至少 6 个
  expect(seen.size).toBeGreaterThanOrEqual(6);
  expect(errors).toEqual([]);
});
