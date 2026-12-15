import { defineConfig } from '@playwright/test';

const rawBase = process.env.SITE_BASE ?? '/';
const base = rawBase.endsWith('/') ? rawBase : `${rawBase}/`;
// E2E_PORT：预览服务器端口，默认 4399（不用 Astro 默认的 4321，避免和本机其他服务冲突）
const port = process.env.E2E_PORT ?? '4399';
const origin = `http://localhost:${port}`;

export default defineConfig({
  testDir: 'tests/e2e',
  fullyParallel: true,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? 'github' : 'list',
  use: { baseURL: `${origin}${base}`, trace: 'retain-on-failure' },
  projects: [
    { name: 'desktop', use: { browserName: 'chromium', viewport: { width: 1280, height: 800 } } },
    {
      name: 'mobile',
      use: { browserName: 'chromium', viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true, deviceScaleFactor: 3 },
    },
  ],
  webServer: {
    command: `npx astro preview --port ${port}`,
    url: `${origin}${base}`,
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
    // 在 AI 编码助手的终端里，astro preview 会自动转入后台运行；'0' 关掉这个行为，让 Playwright 能管理它的进程
    env: { ASTRO_PREVIEW_BACKGROUND: '0' },
  },
});
