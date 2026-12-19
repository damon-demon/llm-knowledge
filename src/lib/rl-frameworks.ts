// rl-frameworks 页 Compare 面板的数据：verl、OpenRLHF、slime、AReaL 默认怎样摆放训练和生成，
// 同步还是异步、过时的数据怎样限制、权重怎样同步。全是 2026-12-18 读的文档和代码里的事实，没有算出来的数。

export const RF_KINDS = ['verl', 'openrlhf', 'slime', 'areal'] as const;
export type RfKind = (typeof RF_KINDS)[number];

export const RF_NAME: Record<RfKind, string> = { verl: 'verl', openrlhf: 'OpenRLHF', slime: 'slime', areal: 'AReaL' };

/** 读的版本：发布版本号；面板的每一行按这个 tag 的文档和代码核对 */
export const RF_VERSION: Record<RfKind, string> = { verl: 'v0.10.0', openrlhf: 'v0.12.0', slime: 'v0.4.0', areal: 'v2.1.2' };

/** 面板里画的卡数 */
export const RF_GPUS = 8;

/** 一张卡做什么：both 是训练和生成分时共用，train 只训练，gen 只生成 */
export type RfGpu = 'both' | 'train' | 'gen';

export type RfKey = 'place' | 'async' | 'wsync';
export interface RfLine {
  k: '摆放' | '同步' | '过时' | '权重';
  hl: RfKey;
  /** 反引号里的是代码 */
  v: string;
}
export interface RfPanel {
  /** 默认摆放时分给训练的卡数；等于 RF_GPUS 表示训练和生成共用全部的卡 */
  train: number;
  gpuNote: string;
  lines: RfLine[];
}

const LINE_KEY: Record<RfLine['k'], RfKey> = { 摆放: 'place', 同步: 'async', 过时: 'async', 权重: 'wsync' };
const line = (k: RfLine['k'], v: string): RfLine => ({ k, hl: LINE_KEY[k], v });

const PANELS: Record<RfKind, RfPanel> = {
  verl: {
    train: RF_GPUS,
    gpuNote: '8 张卡都分时做训练和生成',
    lines: [
      line('摆放', '默认同卡（`hybrid_engine`）；`separate_async` 让生成用单独的卡'),
      line('同步', '默认 `sync`；两种异步 `colocate_async`、`separate_async` 都能 partial rollout'),
      line('过时', '从开始生成到训练最多差 8 个版本，超了默认丢掉；上限是 `max_off_policy_threshold`'),
      line('权重', '同卡用 `naive`（all_gather）；分卡要 `nccl`、`nixl`、`mooncake` 等'),
    ],
  },
  openrlhf: {
    train: 4,
    gpuNote: '训练和生成各 4 张是示意，比例自己配',
    lines: [
      line('摆放', '不加选项时各模型和 vLLM 分卡；`--train.colocate_all` 加两个 sleep 选项改成同卡（文档推荐）'),
      line('同步', '默认同步；`--train.async_enable` 异步，这时 vLLM 单独一组卡，也能 partial rollout'),
      line('过时', '生成和训练之间的队列默认深度 1，越大越 off-policy；参数是 `--train.async_queue_size`'),
      line('权重', '同卡用 `CUDA IPC`；分卡用 `NCCL` 广播，按摆放自动选'),
    ],
  },
  slime: {
    train: 4,
    gpuNote: '训练和生成各 4 张是示意，比例自己配',
    lines: [
      line('摆放', '默认分卡，训练和生成各配卡数；`--colocate` 改成同卡'),
      line('同步', '默认同步；rollout 函数换成 fully async 的那个就是异步，要分卡才有重叠'),
      line('过时', '只记录 `staleness/mean` 和 `staleness/max`，文档里没找到上限'),
      line('权重', '同卡用 `CUDA IPC`；分卡用 `NCCL` 或磁盘'),
    ],
  },
  areal: {
    train: 4,
    gpuNote: '训练和生成各 4 张，和 GSM8K 的例子一样',
    lines: [
      line('摆放', '默认分卡（`separation`）；`NCCL` 同步要求训练和生成不共用卡'),
      line('同步', '`max_head_offpolicyness` 默认 0，就是同步，大于 0 是异步；也能 partial rollout'),
      line('过时', '最多落后的版本数就是这个参数，文档说常用 2 到 8'),
      line('权重', '默认 `xccl`（`NCCL` 广播），也可以经磁盘；论文 v5 里经分布式存储'),
    ],
  },
};

export function rfPanel(kind: RfKind): RfPanel {
  return PANELS[kind];
}

/** 默认摆放下每张卡做什么：前 train 张训练、其余生成；train 等于 RF_GPUS 时全部分时共用 */
export function rfGpus(train: number): RfGpu[] {
  if (!Number.isInteger(train) || train < 1 || train > RF_GPUS) throw new Error(`train must be an integer in [1, ${RF_GPUS}]`);
  if (train === RF_GPUS) return Array.from({ length: RF_GPUS }, () => 'both');
  return Array.from({ length: RF_GPUS }, (_, i) => (i < train ? 'train' : 'gen'));
}

export interface RfSeg {
  code: boolean;
  text: string;
}

/** 把一行字按反引号拆成文字和代码；反引号不成对时抛错 */
export function rfSegs(v: string): RfSeg[] {
  const parts = v.split('`');
  if (parts.length % 2 === 0) throw new Error(`unpaired backtick: ${v}`);
  return parts.map((text, i) => ({ code: i % 2 === 1, text })).filter((s) => s.text !== '');
}

export interface RfRun {
  pre: string;
  code: string;
  post: string;
}

const CLOSE = /^[，、；：。）]+/;

/** 排版用：代码段连同紧挨着它的「（」和后面的「，、；：。）」算一组，整组一起换行，标点不落到行首 */
export function rfRuns(v: string): (string | RfRun)[] {
  const out: (string | RfRun)[] = [];
  for (const s of rfSegs(v)) {
    const last = out[out.length - 1];
    if (!s.code) {
      let rest = s.text;
      if (last !== undefined && typeof last !== 'string') {
        const m = CLOSE.exec(rest);
        if (m) {
          last.post = m[0];
          rest = rest.slice(m[0].length);
        }
      }
      if (rest !== '') out.push(rest);
    } else if (typeof last === 'string' && last.endsWith('（')) {
      const head = last.slice(0, -1);
      if (head === '') out.pop();
      else out[out.length - 1] = head;
      out.push({ pre: '（', code: s.text, post: '' });
    } else {
      out.push({ pre: '', code: s.text, post: '' });
    }
  }
  return out;
}

const SEP = /[_./-]/;
const WORD = /[^_./-]/;

/** 排版用：配置名比一行还长时只在 `_`、`.`、`-`、`/` 后面断开，开头的 `--` 不和后面的字分开；组件在各段之间放 <wbr> */
export function rfCodeParts(code: string): string[] {
  const parts: string[] = [];
  let cur = '';
  for (const ch of code) {
    if (!SEP.test(ch) && SEP.test(cur.slice(-1)) && WORD.test(cur)) {
      parts.push(cur);
      cur = '';
    }
    cur += ch;
  }
  if (cur !== '') parts.push(cur);
  return parts;
}
