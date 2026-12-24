import { expect, test, type Locator } from '@playwright/test';
import { expectFiguresFit, point, tokenColor } from './viz-helpers';

const URL = 'rl-gym/rl-frameworks/';
const TITLE = '「RL 训练框架：verl、OpenRLHF、slime 与 AReaL 的架构」那一页';
const CODE = 'figure.ac';
const LINES = {
  place: 'return t_gen + t_logp + t_train + t_switch',
  async: 'return max(gen, train) + t_sync',
  wsync: 'return total / shards',
} as const;
const panel = (page: import('@playwright/test').Page, kind: string) => page.locator(`.rfp[data-rfp="${kind}"]`);
const gpus = (loc: Locator) => loc.locator('.rfp__gpu').evaluateAll((gs) => gs.map((g) => g.className.replace('rfp__gpu rfp__gpu--', '')));

test('four panels with the default placement on 8 GPUs and four lines each, and a table of four frameworks', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL);
  await expect(page.locator('.cmp__panel')).toHaveCount(4);
  await expect(page.locator('.cmp__name')).toHaveText(['verl', 'OpenRLHF', 'slime', 'AReaL']);
  await expect(page.locator('.cmp__arrow:visible')).toHaveCount(0);
  await expect(page.locator('.rfp')).toHaveCount(4);
  expect(await gpus(panel(page, 'verl'))).toEqual(Array(8).fill('both'));
  for (const k of ['openrlhf', 'slime', 'areal']) {
    expect(await gpus(panel(page, k)), k).toEqual(['train', 'train', 'train', 'train', 'gen', 'gen', 'gen', 'gen']);
  }
  await expect(page.locator('.rfp__line .rfp__k')).toHaveText(Array(4).fill(['摆放', '同步', '过时', '权重']).flat());
  await expect(panel(page, 'verl').locator('.rfp__cap')).toHaveText('8 张卡都分时做训练和生成');
  await expect(panel(page, 'areal').locator('.rfp__cap')).toHaveText('训练和生成各 4 张，和 GSM8K 的例子一样');
  await expect(panel(page, 'verl').locator('.rfp__line[data-k="过时"]')).toHaveText(/最多差 8 个版本，超了默认丢掉；上限是 max_off_policy_threshold/);
  await expect(panel(page, 'openrlhf').locator('.rfp__line[data-k="过时"] code')).toHaveText('--train.async_queue_size');
  await expect(panel(page, 'slime').locator('.rfp__line[data-k="过时"] code')).toHaveText(['staleness/mean', 'staleness/max']);
  await expect(panel(page, 'areal').locator('.rfp__line[data-k="同步"] code')).toHaveText('max_head_offpolicyness');

  await expect(page.locator('.cmp__table thead th')).toHaveText(['框架', '控制', '摆放', '训练后端', '推理引擎', '同步还是异步', '权重同步']);
  await expect(page.locator('.cmp__table tbody th')).toHaveText(['verl', 'OpenRLHF', 'slime', 'AReaL']);
  await expect(page.locator('.cmp__table td[data-hl="place"]')).toHaveText(['共置', '分卡', '分卡', '分卡']);
  await expect(page.locator('.cmp__table td[data-hl="wsync"]')).toHaveText(['all_gather 或 NCCL', 'IPC 或 NCCL', 'IPC、NCCL、磁盘', 'NCCL 或磁盘']);
  expect(errors).toEqual([]);
});

test('each linked line of the code lights its lines of the panels and its column of the table', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const code = page.locator(CODE);
  for (const [key, n] of [
    // 「摆放」的表头和 4 格 + 每个面板的卡和「摆放」一行（4 × 2）+ 代码一行
    ['place', 14],
    // 「同步还是异步」的表头和 4 格 + 每个面板的「同步」「过时」两行（4 × 2）+ 代码一行
    ['async', 14],
    // 「权重同步」的表头和 4 格 + 每个面板的「权重」一行 + 代码一行
    ['wsync', 10],
  ] as const) {
    await page.goto(URL);
    const line = code.locator(`.ac__ln[data-hl="${key}"]`);
    await expect(line, key).toHaveCount(1);
    await expect(line, key).toContainText(LINES[key]);
    await line.scrollIntoViewIfNeeded();
    await point(line.locator('span').first(), mobile);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('pointing at a panel line, the GPUs or a cell of the table lights the same key and its line of code', async ({ page }, info) => {
  test.slow();
  const mobile = info.project.name === 'mobile';
  const lit = page.locator(`${CODE} .ac__ln[data-hl-on]`);
  for (const [target, key, n] of [
    ['.rfp[data-rfp="slime"] .rfp__place', 'place', 14],
    ['.cmp__table td[data-hl="async"]', 'async', 14],
    ['.rfp[data-rfp="areal"] .rfp__line[data-k="过时"]', 'async', 14],
    ['.rfp[data-rfp="verl"] .rfp__line[data-k="权重"]', 'wsync', 10],
  ] as const) {
    await page.goto(URL);
    const t = page.locator(target).first();
    await t.scrollIntoViewIfNeeded();
    await point(t, mobile);
    await expect(lit, key).toContainText(LINES[key]);
    await expect(page.locator('[data-hl-on]'), key).toHaveCount(n);
  }
});

test('the other columns light nothing, and the code is the step-time model, the split and the sync bytes', async ({ page }) => {
  await page.goto(URL);
  await expect(page.locator('.cmp__table thead th[data-hl]')).toHaveCount(3);
  await expect(page.locator('.rfp__cap[data-hl]')).toHaveCount(0);
  const code = page.locator(CODE);
  await expect(code.locator('.ac__file')).toHaveText('solutions/rl-gym/rl_frameworks.py');
  await expect(code.locator('.ac__ln').first()).toHaveText('def colocated_step_time(t_gen, t_logp, t_train, t_switch):');
  await expect(code.locator('.ac__seg[data-step]')).toHaveCount(7); // 6 个 @step，加上第 1 步之前的 def 一行
  await expect(code.locator('.ac__mark--warn')).toHaveCount(1);
  await expect(code.locator('.ac__mark--ask')).toHaveCount(1);
  await expect(code.locator('.ac__ln[data-hl]')).toHaveCount(3);
  await expect(page.locator('#interview .qi')).toHaveCount(5);
  await expect(page.locator('#interview .qi[data-type="对比"]')).toHaveCount(1);
  await expect(page.locator('#interview .qi[data-type="手撕"]')).toHaveCount(0);
  await expect(page.locator('#interview .qi__fig')).toHaveCount(1);
  for (const title of [
    'Actor-critic：critic、TD 误差与 n 步回报',
    'baseline、优势与方差缩减',
    'PPO 细节：clip、GAE 与 value model',
    '从 Gym 到 LLM 环境：reset / step、多轮交互与观测掩码',
    '异步 rollout：长尾、过时数据与 decoupled PPO',
    'ZeRO-1/2/3 与 FSDP',
  ]) {
    await expect(page.locator('.article'), title).toContainText(`「${title}」那一页`);
  }
});

test('training GPUs are accent, generation GPUs muted and shared ones half and half, in dark mode', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(URL);
  const style = (loc: Locator, prop: 'backgroundColor' | 'backgroundImage' | 'borderTopColor') => loc.evaluate((el, p) => getComputedStyle(el)[p], prop);
  const accent = await tokenColor(page, '--accent');
  const muted = await tokenColor(page, '--viz-muted');
  const train = page.locator('.rfp__gpu--train').first();
  expect(await style(train, 'backgroundColor')).toBe(accent);
  expect(await style(train, 'borderTopColor')).toBe(accent);
  const gen = page.locator('.rfp__gpu--gen').first();
  expect(await style(gen, 'backgroundColor')).toBe(muted);
  const both = page.locator('.rfp__gpu--both').first();
  expect(await style(both, 'borderTopColor')).toBe(accent);
  expect(await style(both, 'backgroundImage')).toBe(`linear-gradient(${accent} 50%, ${muted} 50%)`);
});

test('the panels fit, no line sticks out, configuration names break only after _ . - /, no line starts with punctuation, and the notes take two lines at most', async ({ page }) => {
  await page.goto(URL);
  // 按字符的 Range 矩形分行：top 比本行第一个字大半个行高以上就是新的一行（代码和中文的字体不同，同一行的 top 也不一样）
  const split = (els: Element[]) =>
    els.map((root) => {
      const half = parseFloat(getComputedStyle(root).lineHeight) / 2;
      const out: string[] = [];
      let top: number | null = null;
      let line = '';
      const tw = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      for (let n = tw.nextNode() as Text | null; n; n = tw.nextNode() as Text | null) {
        for (let i = 0; i < n.length; i++) {
          const r = document.createRange();
          r.setStart(n, i);
          r.setEnd(n, i + 1);
          const rc = r.getClientRects()[0];
          if (rc && rc.width > 0) {
            if (top === null) top = rc.top;
            else if (rc.top > top + half) {
              out.push(line);
              line = '';
              top = rc.top;
            }
          }
          line += n.data[i];
        }
      }
      out.push(line);
      return out;
    });
  // 配置名连同紧挨着的括号和标点是一组，组里不换行，只在组件放的 <wbr> 处断开
  const ws = await page.locator('.rfp__c').evaluateAll((gs) => gs.map((g) => getComputedStyle(g).whiteSpace));
  expect(ws).toEqual(Array(25).fill('nowrap'));
  // 先量项目本身的宽度（1280、390），再量 768（iPad 竖屏，四个面板并排，每栏约 144 px）
  for (const width of [0, 768]) {
    const at = width ? `${width} px` : 'project width';
    if (width) await page.setViewportSize({ width, height: 1024 });
    await expectFiguresFit(page);
    // 每一行、行里放字的 .rfp__v 和卡的那一块：子元素都不伸出右边（伸进 .rfp__line 的内边距也算伸出）
    const over = await page.locator('.rfp__line, .rfp__v, .rfp__place').evaluateAll((rows) =>
      rows.flatMap((r) => [...r.querySelectorAll('*')].filter((c) => c.getBoundingClientRect().right > r.getBoundingClientRect().right + 0.5).map((c) => c.textContent)),
    );
    expect(over, at).toEqual([]);
    const codes = await page.locator('.rfp__v code').evaluateAll(split);
    expect(codes.length, at).toBe(25);
    if (!width) expect(codes.map((c) => c.length), at).toEqual(Array(codes.length).fill(1));
    // 768 下栏窄，长的配置名可以断开，但只在 _ . - / 后面，开头的 -- 不单独成行
    for (const c of codes) {
      const ok = c.slice(0, -1).every((x) => /[_./-]$/.test(x) && /[^_./-]/.test(x)) && c.slice(1).every((x) => /^[^_./-]/.test(x));
      expect(ok, `${at}: ${c.join(' / ')}`).toBe(true);
    }
    const starts = (await page.locator('.rfp__v').evaluateAll(split)).flatMap((ls) => ls.slice(1)).filter((l) => /^[，、；：。）]/.test(l));
    expect(starts, at).toEqual([]);
    // 说明只在项目本身的宽度查：768 下 AReaL 的说明占 3 行
    if (!width) {
      // 说明的行数按 Range 的矩形数不同的 top 算，不用元素高度（含 padding）
      const notes = await page.locator('.cmp__note').evaluateAll((els) =>
        els.map((n) => {
          const r = document.createRange();
          r.selectNodeContents(n);
          return new Set([...r.getClientRects()].map((x) => Math.round(x.top))).size;
        }),
      );
      expect(notes.every((n) => n >= 1 && n <= 2), String(notes)).toBe(true);
    }
  }
});

test('seven pages point here, six list it as related, and rl-frameworks closes the ten pages of rl-gym', async ({ page }) => {
  test.slow();
  await page.goto(URL);
  const related = await page.locator('#related a').evaluateAll((as) => as.map((a) => a.getAttribute('href')?.split('/').filter(Boolean).pop()));
  expect(related.sort()).toEqual(['async-rollout', 'fault-tolerance', 'pd-disaggregation', 'speculative-decoding', 'tensor-parallel', 'zero-fsdp']);
  const back = ['rl-gym/async-rollout/', 'distributed/zero-fsdp/', 'inference/speculative-decoding/', 'inference/pd-disaggregation/', 'distributed/tensor-parallel/', 'distributed/fault-tolerance/'];
  for (const p of [...back, 'rl-gym/rl-env-interface/']) {
    await page.goto(p);
    await expect(page.locator('.article'), p).toContainText(TITLE);
  }
  for (const p of back) {
    await page.goto(p);
    await expect(page.locator('#related a[href$="rl-gym/rl-frameworks/"]'), p).toHaveCount(1);
  }
  await page.goto('rl-gym/');
  const ids = await page.locator('article[data-topic]').evaluateAll((els) => els.map((el) => el.getAttribute('data-topic')));
  expect(ids).toEqual([
    'rl-env-interface',
    'verifiers',
    'reward-shaping',
    'code-env-hacking',
    'tool-use-rl',
    'multi-turn-credit',
    'env-scaling',
    'difficulty-curriculum',
    'async-rollout',
    'rl-frameworks',
  ]);
  await expect(page.locator('article[data-topic="rl-frameworks"]')).toContainText('5 道面试题 · 含手撕');
});
