import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import RlFwPanel from '../../src/components/viz/RlFwPanel';
import { RF_GPUS, RF_KINDS, RF_NAME, RF_VERSION, rfCodeParts, rfGpus, rfPanel, rfRuns, rfSegs, type RfKind } from '../../src/lib/rl-frameworks';

const render = (kind: RfKind) => renderToStaticMarkup(<RlFwPanel kind={kind} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const gpus = (html: string) => [...html.matchAll(/<span class="rfp__gpu rfp__gpu--(\w+)" data-gpu="(\d)"><\/span>/g)].map((m) => `${m[2]}${m[1]}`);
const lines = (html: string) =>
  [...html.matchAll(/<p class="rfp__line" data-hl="(\w+)" data-k="([^"]+)"><span class="rfp__k">([^<]+)<\/span><span class="rfp__v">(.*?)<\/span><\/p>/g)].map(
    (m) => [m[1], m[2], m[3], m[4].replace(/<wbr\/>/g, '').replace(/<span>([^<]*)<\/span>/g, '$1').replace(/<span class="rfp__c">([^<]*)<code>([^<]*)<\/code>([^<]*)<\/span>/g, '$1`$2`$3')].join('|'),
  );

describe('the panel data', () => {
  it('four frameworks in the order of the table, with the versions read', () => {
    expect([...RF_KINDS]).toEqual(['verl', 'openrlhf', 'slime', 'areal']);
    expect(RF_KINDS.map((k) => RF_NAME[k])).toEqual(['verl', 'OpenRLHF', 'slime', 'AReaL']);
    expect(RF_KINDS.map((k) => RF_VERSION[k])).toEqual(['v0.10.0', 'v0.12.0', 'v0.4.0', 'v2.1.2']);
    expect(RF_GPUS).toBe(8);
  });

  it('verl shares all 8 GPUs by default, the other three split them', () => {
    expect(RF_KINDS.map((k) => rfPanel(k).train)).toEqual([8, 4, 4, 4]);
  });

  it('rfGpus marks the first train GPUs for training and the rest for generation, all shared when train is 8', () => {
    expect(rfGpus(8)).toEqual(Array(8).fill('both'));
    expect(rfGpus(4)).toEqual(['train', 'train', 'train', 'train', 'gen', 'gen', 'gen', 'gen']);
    expect(rfGpus(7)).toEqual([...Array(7).fill('train'), 'gen']);
    expect(rfGpus(1)).toEqual(['train', ...Array(7).fill('gen')]);
    for (const bad of [0, 9, 2.5, -1]) expect(() => rfGpus(bad)).toThrow(/integer in \[1, 8\]/);
  });

  it('rfSegs splits on backticks, drops empty text and rejects an unpaired backtick', () => {
    expect(rfSegs('默认 `sync`；可异步')).toEqual([
      { code: false, text: '默认 ' },
      { code: true, text: 'sync' },
      { code: false, text: '；可异步' },
    ]);
    expect(rfSegs('`xccl`')).toEqual([{ code: true, text: 'xccl' }]);
    expect(rfSegs('没有代码')).toEqual([{ code: false, text: '没有代码' }]);
    expect(() => rfSegs('半个 `反引号')).toThrow(/unpaired/);
  });

  it('rfRuns keeps the bracket before a code and the punctuation after it in its group', () => {
    expect(rfRuns('默认同卡（`a`）；`b` 让生成用单独的卡')).toEqual(['默认同卡', { pre: '（', code: 'a', post: '）；' }, { pre: '', code: 'b', post: '' }, ' 让生成用单独的卡']);
    expect(rfRuns('分卡要 `x`、`y` 或 `z`')).toEqual(['分卡要 ', { pre: '', code: 'x', post: '、' }, { pre: '', code: 'y', post: '' }, ' 或 ', { pre: '', code: 'z', post: '' }]);
    expect(rfRuns('（`a`），超了')).toEqual([{ pre: '（', code: 'a', post: '），' }, '超了']);
    expect(rfRuns('，开头的逗号不属于任何一组')).toEqual(['，开头的逗号不属于任何一组']);
    // 配置名只在 _ . - / 后面分段，开头的 -- 和连着的分隔符不单独成段，空格不分段
    expect(rfCodeParts('--train.async_queue_size')).toEqual(['--train.', 'async_', 'queue_', 'size']);
    expect(rfCodeParts('max_off_policy_threshold')).toEqual(['max_', 'off_', 'policy_', 'threshold']);
    expect(rfCodeParts('staleness/mean')).toEqual(['staleness/', 'mean']);
    expect(rfCodeParts('a-b')).toEqual(['a-', 'b']);
    expect(rfCodeParts('--colocate')).toEqual(['--colocate']);
    expect(rfCodeParts('a__b_')).toEqual(['a__', 'b_']);
    expect(rfCodeParts('CUDA IPC')).toEqual(['CUDA IPC']);
  });

  it('every line keys 摆放 to place, 同步 and 过时 to async and 权重 to wsync', () => {
    for (const k of RF_KINDS) {
      expect(rfPanel(k).lines.map((l) => `${l.k}:${l.hl}`)).toEqual(['摆放:place', '同步:async', '过时:async', '权重:wsync']);
    }
  });
});

describe('RlFwPanel', () => {
  it('draws the default placement as 8 GPUs', () => {
    expect(gpus(render('verl'))).toEqual(['0both', '1both', '2both', '3both', '4both', '5both', '6both', '7both']);
    for (const k of ['openrlhf', 'slime', 'areal'] as const) {
      expect(gpus(render(k))).toEqual(['0train', '1train', '2train', '3train', '4gen', '5gen', '6gen', '7gen']);
    }
  });

  it('each panel carries its kind, its placement and the note under the GPUs', () => {
    expect(render('verl')).toContain('<div class="rfp" data-rfp="verl"><div class="rfp__place" data-hl="place" data-train="8">');
    expect(render('areal')).toContain('<div class="rfp" data-rfp="areal"><div class="rfp__place" data-hl="place" data-train="4">');
    expect(RF_KINDS.map((k) => render(k).match(/<p class="rfp__cap">([^<]*)<\/p>/)?.[1])).toEqual([
      '8 张卡都分时做训练和生成',
      '训练和生成各 4 张是示意，比例自己配',
      '训练和生成各 4 张是示意，比例自己配',
      '训练和生成各 4 张，和 GSM8K 的例子一样',
    ]);
  });

  it('verl: colocated by default, two asynchronous modes, at most 8 versions, naive or a network engine', () => {
    expect(lines(render('verl'))).toEqual([
      'place|摆放|摆放|默认同卡（`hybrid_engine`）；`separate_async` 让生成用单独的卡',
      'async|同步|同步|默认 `sync`；两种异步 `colocate_async`、`separate_async` 都能 partial rollout',
      'async|过时|过时|从开始生成到训练最多差 8 个版本，超了默认丢掉；上限是 `max_off_policy_threshold`',
      'wsync|权重|权重|同卡用 `naive`（all_gather）；分卡要 `nccl`、`nixl`、`mooncake` 等',
    ]);
  });

  it('OpenRLHF: split unless colocate_all, asynchronous with its own vLLM GPUs, a queue of depth 1, CUDA IPC on shared GPUs and NCCL otherwise', () => {
    expect(lines(render('openrlhf'))).toEqual([
      'place|摆放|摆放|不加选项时各模型和 vLLM 分卡；`--train.colocate_all` 加两个 sleep 选项改成同卡（文档推荐）',
      'async|同步|同步|默认同步；`--train.async_enable` 异步，这时 vLLM 单独一组卡，也能 partial rollout',
      'async|过时|过时|生成和训练之间的队列默认深度 1，越大越 off-policy；参数是 `--train.async_queue_size`',
      'wsync|权重|权重|同卡用 `CUDA IPC`；分卡用 `NCCL` 广播，按摆放自动选',
    ]);
  });

  it('slime: split unless --colocate, a fully async rollout function, staleness only recorded, IPC or NCCL or disk', () => {
    expect(lines(render('slime'))).toEqual([
      'place|摆放|摆放|默认分卡，训练和生成各配卡数；`--colocate` 改成同卡',
      'async|同步|同步|默认同步；rollout 函数换成 fully async 的那个就是异步，要分卡才有重叠',
      'async|过时|过时|只记录 `staleness/mean` 和 `staleness/max`，文档里没找到上限',
      'wsync|权重|权重|同卡用 `CUDA IPC`；分卡用 `NCCL` 或磁盘',
    ]);
  });

  it('AReaL: separation, eta 0 by default, typical 2 to 8, xccl or disk', () => {
    expect(lines(render('areal'))).toEqual([
      'place|摆放|摆放|默认分卡（`separation`）；`NCCL` 同步要求训练和生成不共用卡',
      'async|同步|同步|`max_head_offpolicyness` 默认 0，就是同步，大于 0 是异步；也能 partial rollout',
      'async|过时|过时|最多落后的版本数就是这个参数，文档说常用 2 到 8',
      'wsync|权重|权重|默认 `xccl`（`NCCL` 广播），也可以经磁盘；论文 v5 里经分布式存储',
    ]);
  });

  it('per panel the GPU block and the 摆放 line on place, two lines on async, one on wsync, code in <code> and no comment nodes', () => {
    for (const k of RF_KINDS) {
      const html = render(k);
      expect(count(html, /data-hl="place"/g)).toBe(2);
      expect(count(html, /data-hl="async"/g)).toBe(2);
      expect(count(html, /data-hl="wsync"/g)).toBe(1);
      expect(count(html, /<p class="rfp__line"/g)).toBe(4);
      expect(count(html, /<span class="rfp__gpu /g)).toBe(8);
      expect(html).not.toContain('`');
      expect(html).not.toContain('<!--');
    }
    expect(count(render('verl'), /<code>/g)).toBe(10);
    expect(count(render('verl'), /<span class="rfp__c">/g)).toBe(10);
    // 一组之外的文字不以标点开头，也不以「（」结尾
    for (const k of RF_KINDS) for (const t of render(k).matchAll(/<span>([^<]*)<\/span>/g)) expect(t[1], t[1]).not.toMatch(/^[，、；：。）]|（$/);
    expect(count(render('slime'), /<code>/g)).toBe(5);
    expect(count(render('openrlhf'), /<code>/g)).toBe(5);
    expect(count(render('areal'), /<code>/g)).toBe(5);
    // 配置名里的 <wbr> 只在 _ . - / 后面：verl 7 个、OpenRLHF 7 个、slime 2 个、AReaL 2 个
    expect(RF_KINDS.map((k) => count(render(k), /<wbr\/>/g))).toEqual([7, 7, 2, 2]);
    expect(render('verl')).toContain('（<code>hybrid_<wbr/>engine</code>）；</span>');
    expect(render('verl')).toContain('<code>max_<wbr/>off_<wbr/>policy_<wbr/>threshold</code></span>');
    expect(render('openrlhf')).toContain('<code>--train.<wbr/>async_<wbr/>queue_<wbr/>size</code></span>');
    expect(render('slime')).toContain('<code>--colocate</code></span>');
    expect(render('slime')).toContain('<code>staleness/<wbr/>mean</code></span>');
    expect(render('areal')).toContain('<code>max_<wbr/>head_<wbr/>offpolicyness</code></span>');
  });
});
