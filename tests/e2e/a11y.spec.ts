import { expect, test } from '@playwright/test';
import { TOPICS } from './content';

test('keyboard focus shows an accent outline', async ({ page }, info) => {
  test.skip(info.project.name === 'mobile', 'keyboard only');
  await page.goto('./');
  await page.keyboard.press('Tab');
  const focused = page.locator(':focus');
  await expect(focused).toHaveCount(1);
  const s = await focused.evaluate((el) => ({ style: getComputedStyle(el).outlineStyle, width: getComputedStyle(el).outlineWidth }));
  expect(s).toEqual({ style: 'solid', width: '2px' });
});

test('text on the accent color stays readable in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto('./');
  const pressed = page.locator('.seg button[aria-pressed="true"]');
  expect(await pressed.evaluate((el) => getComputedStyle(el).color)).toBe('rgb(15, 17, 21)');
});

test('the 未审核 badge uses the darker warning text color', async ({ page }) => {
  const unreviewed = TOPICS.find((t) => !t.reviewed);
  test.skip(!unreviewed, 'every topic is reviewed');
  await page.emulateMedia({ colorScheme: 'light' });
  await page.goto(`${unreviewed!.module}/${unreviewed!.id}/`);
  expect(await page.locator('.badge--warn').evaluate((el) => getComputedStyle(el).color)).toBe('rgb(138, 92, 0)');
});

test('the focus ring stays visible inside the clipped segmented controls', async ({ page }, info) => {
  test.skip(info.project.name === 'mobile', 'keyboard only');
  await page.goto('./');
  await page.keyboard.press('Tab'); // 进入键盘模式，之后 .focus() 才会匹配 :focus-visible
  const ring = (loc: ReturnType<typeof page.locator>) =>
    loc.evaluate((el) => {
      el.focus();
      const cs = getComputedStyle(el);
      return {
        visible: el.matches(':focus-visible'),
        offset: cs.outlineOffset,
        color: cs.outlineColor,
        onAccent: (() => {
          const probe = document.createElement('i');
          probe.style.color = getComputedStyle(document.documentElement).getPropertyValue('--on-accent');
          document.body.append(probe);
          const c = getComputedStyle(probe).color;
          probe.remove();
          return c;
        })(),
      };
    });
  const pressed = await ring(page.locator('[data-mode-btn][aria-pressed="true"]'));
  expect(pressed.visible).toBe(true);
  expect(pressed.offset).toBe('-4px');
  expect(pressed.color).toBe(pressed.onAccent);
  const idle = await ring(page.locator('[data-mode-btn][aria-pressed="false"]'));
  expect(idle.visible).toBe(true);
  expect(idle.offset).toBe('-2px');

  await page.goto('quiz/');
  await page.keyboard.press('Tab');
  const tab = await ring(page.locator('.tabs button[aria-selected="true"]'));
  expect(tab.visible).toBe(true);
  expect(tab.offset).toBe('-4px');
  expect(tab.color).toBe(tab.onAccent);
  const idleTab = await ring(page.locator('.tabs button[aria-selected="false"]'));
  expect(idleTab.offset).toBe('-2px');
});

test('AnnotatedCode notes, reveal buttons and inline code keep AA contrast in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto('transformer/attention-variants/');
  await page.locator('figure.ac .ac__mark--warn').click();
  const bg = await page.locator('figure.ac .ac__note--warn code').first().evaluate((el) => getComputedStyle(el).backgroundColor);
  const surface = await page.evaluate(() => {
    const p = document.createElement('i');
    p.style.color = getComputedStyle(document.documentElement).getPropertyValue('--surface');
    document.body.append(p);
    const c = getComputedStyle(p).color;
    p.remove();
    return c;
  });
  expect(bg).toBe(surface);
  const reveal = await page.locator('figure.ac .ac__reveal').first().evaluate((el) => getComputedStyle(el).backgroundColor);
  expect(reveal).toBe(surface);
  // Callout 里的行内代码（页面里目前没有，临时插一个来验证选择器真的生效）
  const callout = await page.locator('.callout__body').first().evaluate((el) => {
    const c = document.createElement('code');
    c.textContent = 'x';
    el.append(c);
    return getComputedStyle(c).backgroundColor;
  });
  expect(callout).toBe(surface);
});
