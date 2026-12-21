import { expect, test } from '@playwright/test';
import { TOPICS } from './content';

// 滑块的标签不换行时，太长的标签会把滑块的轨道挤没（11c 终审 I1、D190）：
// 在每个知识点页上、几个常见的宽度下，每个滑块的轨道都要至少 100 像素宽。
// 600 宽以下滑块单独占一行（viz.css 的 max-width: 600px），390 和 600 也量一遍；宽度在测试里设，所以只在桌面项目里跑。
const WIDTHS = [390, 600, 601, 640, 768, 1024, 1280];
const MIN_TRACK = 100;

test('every slider on every topic page keeps a track at least 100 px wide from 390 to 1280 px', async ({ page }, info) => {
  test.skip(info.project.name !== 'desktop', 'viewport widths are set in the test');
  // 一个测试走遍每个知识点页，时间随页数涨：127 页时本机 44 秒，CI 上 test.slow() 的 90 秒已经不够（87ac89c 的 CI 在 rl-gym/tool-use-rl 超时，重试一次也超时），
  // 所以给 6 分钟，约是本机的 8 倍
  test.setTimeout(360_000);
  const narrow: string[] = [];
  let sliders = 0;
  let pages = 0;
  for (const t of TOPICS) {
    await page.setViewportSize({ width: 1280, height: 800 });
    await page.goto(`${t.module}/${t.id}/`);
    const ranges = page.locator('.viz-slider input[type="range"]');
    const n = await ranges.count();
    if (n === 0) continue;
    sliders += n;
    pages += 1;
    for (const w of WIDTHS) {
      await page.setViewportSize({ width: w, height: 800 });
      const widths = await ranges.evaluateAll((els) =>
        els.map((el) => [el.closest('.viz-slider')?.querySelector('.viz-slider__label span')?.textContent ?? '', el.getBoundingClientRect().width] as const),
      );
      for (const [label, width] of widths) if (width < MIN_TRACK) narrow.push(`${t.module}/${t.id} @${w}: ${label} ${width.toFixed(0)}px`);
      // 轨道的下限不能把一行撑出它的格子：名字、轨道和数值都在这一行的框里
      const over = await page.locator('.viz-slider').evaluateAll((els) =>
        els.filter((el) => el.scrollWidth > el.clientWidth + 1).map((el) => el.querySelector('.viz-slider__label span')?.textContent ?? ''),
      );
      for (const label of over) narrow.push(`${t.module}/${t.id} @${w}: ${label} overflows its cell`);
    }
  }
  // 站内确实有滑块，循环没有空跑
  expect(pages).toBeGreaterThanOrEqual(40);
  expect(sliders).toBeGreaterThan(100);
  expect(narrow).toEqual([]);
});
