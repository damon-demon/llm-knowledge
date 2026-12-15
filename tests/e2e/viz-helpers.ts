import { expect, type Locator, type Page } from '@playwright/test';

/** 页面没有横向溢出，正文里的每个 figure 都在视口内 */
export async function expectFiguresFit(page: Page): Promise<void> {
  // isMobile 时 Chromium 会缩小页面来放下溢出的内容，window.innerWidth 跟着变大，不能用来判断溢出
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(overflow, `横向溢出 ${overflow}px`).toBeLessThanOrEqual(1);
  const vw = page.viewportSize()!.width;
  const figures = await page.locator('.article figure').all();
  expect(figures.length, '页面上没有 figure').toBeGreaterThan(0);
  for (const fig of figures) {
    const b = (await fig.boundingBox())!;
    expect(b.x).toBeGreaterThanOrEqual(0);
    expect(b.x + b.width).toBeLessThanOrEqual(vw + 1);
  }
}

/** 主题变量解析成的颜色，格式和 getComputedStyle 一致（rgb(…)） */
export async function tokenColor(page: Page, token: string): Promise<string> {
  return page.evaluate((t) => {
    const probe = document.createElement('i');
    probe.style.color = getComputedStyle(document.documentElement).getPropertyValue(t);
    document.body.append(probe);
    const c = getComputedStyle(probe).color;
    probe.remove();
    return c;
  }, token);
}

/** 触发联动高亮：电脑上悬停，触屏上点一下 */
export async function point(target: Locator, mobile: boolean): Promise<void> {
  if (mobile) await target.tap();
  else await target.hover();
}

/** 等 client:visible 的岛水合完成（滚到可见，astro-island 去掉 ssr 属性），返回其中的 figure */
export async function hydrate(page: Page, figure: string): Promise<Locator> {
  const fig = page.locator(figure);
  await fig.scrollIntoViewIfNeeded();
  await expect(page.locator(`astro-island:has(${figure})`)).not.toHaveAttribute('ssr', '');
  return fig;
}
