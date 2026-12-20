import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ChatTemplateStepper, { CT_STEPS, ChatTemplateFigure } from '../../src/components/viz/ChatTemplateStepper';
import {
  CT_LENGTHS,
  CT_MAX_LEN,
  CT_MESSAGES,
  CTX,
  ctBlockMask,
  ctCount,
  ctCross,
  ctDocs,
  ctLabelled,
  ctLabels,
  ctPack,
  ctPacked,
  ctPadded,
  ctPositions,
  ctRender,
  ctRoleCounts,
  ctRows,
  ctxX,
  ctxY,
} from '../../src/lib/chat-template';

const render = (step: number) => renderToStaticMarkup(<ChatTemplateFigure step={step} />);
const count = (html: string, s: string) => html.split(s).length - 1;
const texts = (html: string, cls: string) => [...html.matchAll(new RegExp(`class="${cls}"[^>]*>([^<]*)<`, 'g'))].map((m) => m[1]);
const TEXTS = ['<bos>', '<系统>', '简短', '回答', '<eot>', '<用户>', '法国', '首都', '？', '<eot>', '<助手>', '巴黎', '。', '<eot>', '<用户>', '德国', '呢', '？', '<eot>', '<助手>', '柏林', '。', '<eot>'];

describe('rendering, roles and labels', () => {
  it('the template puts a <bos> first and wraps every message in its header and an <eot>: 23 tokens', () => {
    const t = ctRender(CT_MESSAGES);
    expect(t.map((x) => x.text)).toEqual(TEXTS);
    expect(t.filter((x) => x.part === 'header')).toHaveLength(5);
    expect(t.filter((x) => x.part === 'eot')).toHaveLength(5);
    expect(t.filter((x) => x.part === 'content')).toHaveLength(12);
    expect(t[0]).toEqual({ text: '<bos>', role: null, part: 'bos', msg: -1 });
    expect(t[13]).toEqual({ text: '<eot>', role: 'assistant', part: 'eot', msg: 2 });
    // 推理时末尾补一个助手的头，训练时不补
    const g = ctRender(CT_MESSAGES.slice(0, 2), true);
    expect(g.map((x) => x.text)).toEqual([...TEXTS.slice(0, 10), '<助手>']);
    expect(g[10]).toEqual({ text: '<助手>', role: 'assistant', part: 'header', msg: 2 });
    expect(ctRender(CT_MESSAGES.slice(0, 2))).toHaveLength(10);
    expect(() => ctRender([{ role: 'tool' as never, content: 'x' }])).toThrow('unknown role tool');
    expect(() => ctRender([{ role: 'toString' as never, content: 'x' }])).toThrow('unknown role toString');
  });

  it('every token keeps its role: system 4, user 10, assistant 8 and the <bos>', () => {
    expect(ctRoleCounts(ctRender(CT_MESSAGES))).toEqual({ bos: 1, system: 4, user: 10, assistant: 8 });
  });

  it('only the assistant content and its <eot> are labelled; the headers and everything else are -100', () => {
    const t = ctRender(CT_MESSAGES);
    const keep = ctLabelled(t);
    expect(keep.flatMap((k, i) => (k ? [i] : []))).toEqual([11, 12, 13, 20, 21, 22]);
    expect(ctLabels(t)).toEqual([...Array(11).fill(-100), '巴黎', '。', '<eot>', ...Array(6).fill(-100), '柏林', '。', '<eot>']);
    // 助手的头不算（第 10、19 个），<eot> 算
    expect(keep[10]).toBe(false);
    expect(keep[19]).toBe(false);
    // train 也是参数：连 user 一起训，多 2 条 user 的 3 个内容和 <eot>
    expect(ctLabelled(t, ['assistant', 'user']).filter(Boolean)).toHaveLength(6 + 8);
    expect(ctLabelled(t, ['system']).flatMap((k, i) => (k ? [i] : []))).toEqual([2, 3, 4]);
    expect(ctLabels(t, ['system']).filter((x) => x !== -100)).toEqual(['简短', '回答', '<eot>']);
  });

  it('the rows put the <bos> in front of the system message', () => {
    const rows = ctRows(ctRender(CT_MESSAGES));
    expect(rows.map((r) => r.length)).toEqual([5, 5, 4, 5, 4]);
    expect(rows[0].map((c) => c.index)).toEqual([0, 1, 2, 3, 4]);
    expect(rows[4].map((c) => c.token.text)).toEqual(['<助手>', '柏林', '。', '<eot>']);
    expect(() => ctRows(ctRender(CT_MESSAGES, true))).toThrow('token 23 belongs to no row');
  });
});

describe('packing', () => {
  it('next-fit in order: a sample that fills the row exactly stays, one that does not fit opens a new row', () => {
    expect(ctPack(CT_LENGTHS, CT_MAX_LEN)).toEqual([[0, 1], [2, 3]]);
    expect(ctPack([5, 4], 8)).toEqual([[0], [1]]);
    expect(ctPack([5, 4, 3], 8)).toEqual([[0], [1, 2]]);
    // 按顺序装，不回头找空位：第 3 条放得进第 1 行也不回去
    expect(ctPack([5, 6, 3], 8)).toEqual([[0], [1], [2]]);
    expect(ctPack([8], 8)).toEqual([[0]]);
    expect(ctPack([1], 1)).toEqual([[0]]);
    expect(() => ctPack([9], 8)).toThrow('a sample of 9 tokens does not fit in max_len 8');
    for (const bad of [0, 1.5, Number.NaN]) expect(() => ctPack([bad], 8), String(bad)).toThrow('must be a positive integer');
    for (const bad of [0, 2.5, Number.NaN, Number.POSITIVE_INFINITY]) expect(() => ctPack([1], bad), String(bad)).toThrow(`max_len ${bad} must be a positive integer`);
  });

  it('padding: 32 slots with 16 padded against 2 full rows; another set leaves 4 slots in the packed rows', () => {
    expect(ctPadded(CT_LENGTHS, CT_MAX_LEN)).toEqual({ slots: 32, pad: 16 });
    expect(ctPacked(CT_LENGTHS, CT_MAX_LEN)).toEqual({ rows: 2, slots: 16, pad: 0 });
    expect(ctPadded([5, 4, 3], 8)).toEqual({ slots: 24, pad: 12 });
    expect(ctPacked([5, 4, 3], 8)).toEqual({ rows: 2, slots: 16, pad: 4 });
    expect(() => ctPadded([9], 8)).toThrow('does not fit');
    // max_len 也要变：10 时不打包是 40 格、24 格 padding，打包是 5 + 3 和 6 + 2 两行、20 格里 4 格 padding
    expect(ctPadded(CT_LENGTHS, 10)).toEqual({ slots: 40, pad: 24 });
    expect(ctPacked(CT_LENGTHS, 10)).toEqual({ rows: 2, slots: 20, pad: 4 });
    expect(ctPacked(CT_LENGTHS, 6)).toEqual({ rows: 4, slots: 24, pad: 8 });
    expect([ctPadded([1], 1), ctPacked([1], 1)]).toEqual([{ slots: 1, pad: 0 }, { rows: 1, slots: 1, pad: 0 }]);
  });

  it('the block-diagonal causal mask keeps each sample to itself: 21 cells for 5 + 3, and a plain causal mask adds 15', () => {
    const m = ctBlockMask([5, 3]);
    expect(ctCount(m)).toBe(21);
    expect(ctCount(ctCross([5, 3]))).toBe(15);
    expect(ctCount(m) + ctCount(ctCross([5, 3]))).toBe((8 * 9) / 2);
    expect(m[4][0]).toBe(true);
    expect(m[5][4]).toBe(false); // B 的第一个 token 看不到 A
    expect(m[5][5]).toBe(true);
    expect(m[7][5]).toBe(true);
    expect(m[2][3]).toBe(false); // 不看后面的
    expect(ctCross([5, 3])[5][4]).toBe(true);
    expect(ctCount(ctBlockMask([2, 2, 2]))).toBe(9);
    expect(ctDocs([2, 1, 3])).toEqual([0, 0, 1, 2, 2, 2]);
    // 只有一条一个 token 的样本也可以
    expect([ctBlockMask([1]), ctCross([1]), ctPositions([1])]).toEqual([[[true]], [[false]], [0]]);
    for (const bad of [[], [0], [2, 1.5], [Number.NaN]]) {
      expect(() => ctBlockMask(bad), String(bad)).toThrow('must be positive integers');
      expect(() => ctPositions(bad), String(bad)).toThrow('must be positive integers');
    }
  });

  it('position ids start again from 0 in every sample', () => {
    expect(ctPositions([5, 3])).toEqual([0, 1, 2, 3, 4, 0, 1, 2]);
    expect(ctPositions([6, 2])).toEqual([0, 1, 2, 3, 4, 5, 0, 1]);
  });

  it('the layout fits the board', () => {
    expect(ctxX(0)).toBe(CTX.X0);
    expect(ctxX(4) + CTX.CELL_W).toBeLessThanOrEqual(CTX.W - 4);
    expect(ctxY(4) + CTX.CELL_H + 17).toBeLessThanOrEqual(CTX.H - 4);
    expect(CTX.MASK_X + CT_MAX_LEN * CTX.SLOT).toBeLessThanOrEqual(CTX.W - 4);
    expect(CTX.X0 + CT_MAX_LEN * CTX.SLOT).toBeLessThan(CTX.MASK_X - 20);
    expect(() => ctxX(5)).toThrow('out of range');
    expect(() => ctxY(5)).toThrow('out of range');
    expect(() => ctxX(-1)).toThrow('out of range');
    expect(() => ctxY(-1)).toThrow('out of range');
  });
});

describe('ChatTemplateStepper', () => {
  it('has five steps and names each step for screen readers', () => {
    expect(CT_STEPS.map((s) => s.title)).toEqual(['消息列表', '套上模板', 'token 和角色', '只给助手的回答标签', '打包、块对角掩码和位置重置']);
    for (let s = 0; s < CT_STEPS.length; s++) expect(render(s)).toContain(`aria-label="对话模板第 ${s + 1} 步：${CT_STEPS[s].title}"`);
    expect(() => render(5)).toThrow('step 5 out of range');
    expect(() => render(-1)).toThrow('step -1 out of range');
    expect(renderToStaticMarkup(<ChatTemplateStepper />)).toContain('对话模板第 1 步：消息列表');
    for (let s = 0; s < CT_STEPS.length; s++) expect(render(s), `step ${s}`).not.toContain('<!-- -->');
  });

  it('step 1 lists the five messages', () => {
    const h = render(0);
    expect(count(h, 'class="ctx__msg"')).toBe(5);
    expect(texts(h, 'ctx__name')).toEqual(['系统', '用户', '助手', '用户', '助手']);
    expect(h).toContain('{ role: &quot;user&quot;, content: &quot;法国 首都 ？&quot; }');
    expect(h).toContain('data-v="msgs">5 条</b>（system 1、user 2、assistant 2）');
    expect(count(h, 'class="ctx__tok ctx__tok--')).toBe(0);
  });

  it('step 2 renders 23 tokens in rows, with the five headers and five <eot> linked', () => {
    const h = render(1);
    expect(count(h, 'class="ctx__tok ctx__tok--')).toBe(23);
    expect(texts(h, 'ctx__v')).toEqual(TEXTS.map((t) => t.replace('<', '&lt;').replace('>', '&gt;')));
    expect(texts(h, 'ctx__idx')).toEqual(Array.from({ length: 23 }, (_, i) => String(i)));
    expect(count(h, 'class="ctx__cell" data-i="1" data-hl="header"')).toBe(1);
    expect(count(h, 'data-hl="header"')).toBe(5 + 1);
    expect(count(h, 'data-hl="eot"')).toBe(5 + 1);
    expect(count(h, 'ctx__tok--assistant')).toBe(0);
    expect(h).toContain('data-v="tokens">23 个 token</b>');
    expect(h).toContain('data-v="header">5 个</b>');
    expect(h).toContain('data-v="eot">5 个</b>');
  });

  it('step 3 colours the tokens by role', () => {
    const h = render(2);
    expect(count(h, 'ctx__tok--system')).toBe(4);
    expect(count(h, 'ctx__tok--user')).toBe(10);
    expect(count(h, 'ctx__tok--assistant')).toBe(8);
    expect(count(h, 'class="ctx__tok ctx__tok--bos"')).toBe(1);
    expect(h).toContain('data-v="roles">system 4、user 10、assistant 8</b>，&lt;bos&gt; 1 个');
    // 标签到下一步才画，这一步格子下面还是编号
    expect(count(h, 'ctx__labbox')).toBe(0);
    expect(count(h, 'class="ctx__idx"')).toBe(23);
  });

  it('step 4 shows the labels: six labelled boxes on the assistant content and <eot>, and -100 everywhere else', () => {
    const h = render(3);
    expect(count(h, 'class="ctx__labbox')).toBe(23);
    expect(count(h, 'class="ctx__labbox ctx__labbox--on"')).toBe(6);
    expect(count(h, 'data-hl="label"')).toBe(6 + 1);
    expect(texts(h, 'ctx__lab ctx__lab--on')).toEqual(['巴黎', '。', '&lt;eot&gt;', '柏林', '。', '&lt;eot&gt;']);
    expect(texts(h, 'ctx__lab')).toEqual(Array(17).fill('-100'));
    expect([...h.matchAll(/class="ctx__labg" data-i="(\d+)" data-hl="label"/g)].map((m) => Number(m[1]))).toEqual([11, 12, 13, 20, 21, 22]);
    expect(count(h, 'ctx__tok--lab')).toBe(6);
    expect(count(h, 'class="ctx__idx"')).toBe(0);
    expect(h).toContain('data-v="label">6 个（26%）</b>，其余 17 个是 -100');
  });

  it('step 5 packs the four samples, draws the mask of the first row and resets the positions', () => {
    const h = render(4);
    // 各补到 8：A、B、C、D 各一组 padding，一共 16 格；打包的两行装满，没有 padding
    expect(count(h, 'data-hl="pad"')).toBe(4 + 1);
    expect(count(h, 'ctx__slot--pad')).toBe(16);
    const slotsOf = (row: string) => h.split(row)[1].split('</g></g>')[0];
    expect(count(slotsOf('class="ctx__prow" data-row="3"'), 'ctx__slot--pad')).toBe(6);
    expect(count(slotsOf('class="ctx__krow" data-row="0"'), 'ctx__slot--pad')).toBe(0);
    expect(count(h, 'ctx__slot ctx__slot--d')).toBe(16 + 16);
    // 相邻的样本颜色交替：A、C 是主色，B、D 是绿色
    const kinds = (row: string) => [...slotsOf(row).matchAll(/ctx__slot--(d0|d1|pad)/g)].map((m) => m[1]).join(' ');
    expect(kinds('class="ctx__krow" data-row="0"')).toBe([...Array(5).fill('d0'), ...Array(3).fill('d1')].join(' '));
    expect(kinds('class="ctx__krow" data-row="1"')).toBe([...Array(6).fill('d0'), ...Array(2).fill('d1')].join(' '));
    expect(kinds('class="ctx__prow" data-row="1"')).toBe([...Array(3).fill('d1'), ...Array(5).fill('pad')].join(' '));
    expect(count(h, 'class="ctx__m ctx__m--on"')).toBe(21);
    expect(count(h, 'class="ctx__m ctx__m--cross"')).toBe(15);
    // 掩码的第 i 行是查询、第 j 列是键，画在 x = 252 + 14j、y = 30 + 14i：下三角里第 4 行第 0 列有、第 0 行第 1 列没有；跨样本的第 5 行第 4 列有、第 4 行第 5 列没有（行列对调就成了上三角）
    expect(h).toContain('class="ctx__m ctx__m--on" x="252" y="86"');
    expect(h).not.toContain('class="ctx__m ctx__m--on" x="266" y="30"');
    expect(h).toContain('class="ctx__m ctx__m--cross" x="308" y="100"');
    expect(h).not.toContain('class="ctx__m ctx__m--cross" x="322" y="86"');
    expect(count(h, 'data-hl="mask"')).toBe(1 + 1);
    expect(count(h, 'data-hl="pos"')).toBe(1 + 1);
    expect(texts(h, 'ctx__s').slice(-8)).toEqual(['0', '1', '2', '3', '4', '0', '1', '2']);
    expect(h).toContain('data-v="pad">32 格，16 格是 padding</b>');
    expect(h).toContain('data-v="rows">2 行，0 格 padding</b>');
    expect(h).toContain('data-v="mask">21 个</b>，普通的因果掩码多放 15 个');
    expect(h).toContain('data-v="pos">0 1 2 3 4 0 1 2</b>');
  });

  it('the captions are built from the same numbers as the figure', () => {
    const caps = CT_STEPS.map((s) => s.caption);
    expect(caps[0]).toContain('5 条，system 1 条、user 2 条、assistant 2 条');
    expect(caps[1]).toContain('一共 23 个');
    expect(caps[1]).toContain('推理时模板在末尾再补一个 <助手>');
    expect(caps[2]).toContain('system 4 个、user 10 个、assistant 8 个');
    expect(caps[3]).toContain('其余 17 个位置是 -100');
    expect(caps[4]).toContain('长度 5、3、6、2 的 4 条样本各补到 8 是 32 格，16 格是 padding');
    expect(caps[4]).toContain('只要 2 行');
    expect(caps[4]).toContain('下三角（21 格），普通的因果掩码还会放进 15 格跨样本的');
  });
});
