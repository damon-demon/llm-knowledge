import { expect, test, type Page } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'alignment-rl/dpo-variants/';
const panel = (page: Page, name: string) => page.locator(`[data-cmp-panel="${name}"]`);

test('four panels: DPO, IPO, KTO and SimPO with their losses at a margin of 0', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('figure.cmp .cmp__name')).toHaveText(['DPO', 'IPO', 'KTO', 'SimPO']);
  await expect(page.locator('.cmp__panels [data-v="zero"]')).toHaveText(['0.69', '4.00', '0.50', '1.31']);
  // DPO 以外的面板都画上 DPO 作对照；KTO 有好、坏两条曲线；IPO 和 SimPO 有竖虚线
  await expect(page.locator('.cmp__panels .dlp__base')).toHaveCount(3);
  await expect(panel(page, 'KTO').locator('.dlp__curve')).toHaveCount(2);
  await expect(page.locator('.cmp__panels .dlp__target')).toHaveCount(2);
  await expect(panel(page, 'SimPO').locator('.dlp__tag--diff')).toHaveText(['不要 π_ref', '按长度平均']);
  await expect(page.locator('.cmp__panels .dlp__tag--diff')).toHaveCount(2);
  await expect(panel(page, 'IPO').locator('.cmp__from')).toHaveText('改成平方');
});

test('pointing at a curve links the four panels, the margin column and the two return lines', async ({ page }, info) => {
  await page.goto(URL);
  await point(panel(page, 'IPO').locator('.dlp__loss text'), info.project.name === 'mobile');
  await expect(page.locator('.cmp__panels .dlp__loss[data-hl-on]')).toHaveCount(4);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('margin 越大时');
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveText(['越大越好，没有上限', '过了目标反而受罚', '越过参考点后饱和', '平移 γ，之后同 DPO']);
  const lines = page.locator('figure.ac .ac__ln[data-hl-on]');
  await expect(lines).toHaveCount(2);
  await expect(lines.nth(0)).toContainText('return ((h - 1 / (2 * tau)) ** 2).mean()');
  await expect(lines.nth(1)).toContainText('return -F.logsigmoid(margin - gamma).mean()');
});

test('the reference and length tags link their table columns and the lines of code', async ({ page }, info) => {
  await page.goto(URL);
  const mobile = info.project.name === 'mobile';
  await point(panel(page, 'SimPO').locator('.dlp__tag[data-hl="ref"]'), mobile);
  await expect(page.locator('.cmp__panels .dlp__tag[data-hl-on]')).toHaveText(['要 π_ref', '要 π_ref', '要 π_ref', '不要 π_ref']);
  await expect(page.locator('figure.cmp th[data-hl-on]')).toHaveText('reference');
  await expect(page.locator('figure.ac .ac__ln[data-hl-on]')).toHaveCount(2);
  await point(panel(page, 'DPO').locator('.dlp__tag[data-hl="len"]'), mobile);
  await expect(page.locator('.cmp__panels .dlp__tag[data-hl-on]')).toHaveText(['序列求和', '序列求和', '序列求和', '按长度平均']);
  await expect(page.locator('figure.cmp td[data-hl-on]')).toHaveText(['否（求和）', '否', '否', '是']);
  const line = page.locator('figure.ac .ac__ln[data-hl-on]');
  await expect(line).toHaveCount(1);
  await expect(line).toContainText('return sequence_logprob(logits, labels, mask) / mask.sum(-1)');
});

test('the tags that differ from DPO stay readable in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const tag = panel(page, 'SimPO').locator('.dlp__tag--diff').first();
  expect(await tag.evaluate((el) => getComputedStyle(el).color)).toBe(await tokenColor(page, '--warn-text'));
});

test('the code is the hand-written solution of the page and reuses sequence_logprob', async ({ page }) => {
  await page.goto(URL);
  const code = page.locator('figure.ac');
  await expect(code).toHaveCount(1);
  await expect(code.locator('.ac__file')).toHaveText('solutions/alignment-rl/dpo_variants.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def ipo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, tau=0.25):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(5);
  await expect(code.locator('.ac__mark--warn')).toHaveCount(2);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(5);
  await expect(code).toContainText('return sequence_logprob(logits, labels, mask) / mask.sum(-1)');
});

test('the glossary sends IPO, KTO and ORPO here, and the PPO, DPO and GRPO page points to this one', async ({ page }) => {
  await page.goto('alignment-rl/ppo-dpo-grpo/');
  await expect(page.locator('#gl-ipo .gl-pop__link')).toHaveAttribute('href', /\/alignment-rl\/dpo-variants\/$/);
  await expect(page.locator('#interview .qi[data-qid="align-choose-method"]')).toContainText('「DPO 变体：IPO / KTO / SimPO」那一页');
  await page.goto(URL);
  for (const id of ['ipo', 'kto', 'orpo']) {
    await expect(page.locator(`#gl-${id}`), id).toHaveCount(1);
    await expect(page.locator(`#gl-${id} .gl-pop__link`), id).toHaveCount(0);
  }
});

test('the panels sit in a row on desktop and in a 2 × 2 grid on mobile, and the figures fit', async ({ page }, info) => {
  await page.goto(URL);
  const box = async (name: string) => (await panel(page, name).locator('.cmp__panel').boundingBox())!;
  const [dpo, ipo, kto, simpo] = [await box('DPO'), await box('IPO'), await box('KTO'), await box('SimPO')];
  if (info.project.name === 'mobile') {
    expect(Math.abs(ipo.y - dpo.y)).toBeLessThan(1);
    expect(kto.y).toBeGreaterThan(dpo.y + dpo.height - 1);
    expect(Math.abs(simpo.y - kto.y)).toBeLessThan(1);
  } else {
    for (const b of [ipo, kto, simpo]) expect(Math.abs(b.y - dpo.y)).toBeLessThan(1);
  }
  await expectFiguresFit(page);
});
