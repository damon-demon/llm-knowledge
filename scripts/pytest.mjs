// 运行 solutions/ 下的 pytest：有 .venv 就用 .venv 里的 Python，否则用 PATH 里的 python3。
import { existsSync } from 'node:fs';
import { spawnSync } from 'node:child_process';

const python = existsSync('.venv/bin/python') ? '.venv/bin/python' : 'python3';
const result = spawnSync(python, ['-m', 'pytest', ...process.argv.slice(2)], { stdio: 'inherit' });
if (result.error) {
  console.error(`无法运行 ${python}：${result.error.message}。安装方法见 README 的「手撕代码」一节。`);
  process.exit(1);
}
process.exit(result.status ?? 1);
