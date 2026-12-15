import { describe, expect, it } from 'vitest';
import { parseAnnotatedCode } from '../../src/lib/annotations';
import { renderCodeHtml } from '../../src/lib/annotated-html';
import { tokenizeCode } from '../../src/lib/code-tokens';

const plain = (code: string) => code.split('\n').map((l) => (l ? [{ content: l }] : []));
const note = (t: string) => `<em>${t}</em>`;

describe('renderCodeHtml', () => {
  it('renders lines, hl keys and escaped text', () => {
    const p = parseAnnotatedCode('if a < b:  # @hl:cmp\n    pass');
    expect(renderCodeHtml(p, plain(p.code), note, 'ac-x')).toBe(
      '<div class="ac__seg" data-step="0"><div class="ac__ln" data-hl="cmp">if a &lt; b:</div><div class="ac__ln">    pass</div></div>',
    );
  });
  it('renders note buttons at the end of the line and hidden notes right after it', () => {
    const p = parseAnnotatedCode('# ⚠️ 小心\n# 💡 为什么\nx = 1');
    expect(renderCodeHtml(p, plain(p.code), note, 'ac-x')).toBe(
      '<div class="ac__seg" data-step="0"><div class="ac__ln">x = 1' +
        '<button type="button" class="ac__mark ac__mark--warn" data-ac-mark aria-expanded="false" aria-controls="ac-x-n0" aria-label="易错点">⚠️</button>' +
        '<button type="button" class="ac__mark ac__mark--ask" data-ac-mark aria-expanded="false" aria-controls="ac-x-n1" aria-label="面试追问">💡</button></div>' +
        '<div class="ac__note ac__note--warn" id="ac-x-n0" hidden><em>小心</em></div>' +
        '<div class="ac__note ac__note--ask" id="ac-x-n1" hidden><em>为什么</em></div></div>',
    );
  });
  it('puts a reveal button before every numbered step', () => {
    const p = parseAnnotatedCode('a = 1\n# @step:1 加一\nb = a + 1\n# @step:2\nc = b');
    expect(renderCodeHtml(p, plain(p.code), note, 'ac-x')).toBe(
      '<div class="ac__seg" data-step="0"><div class="ac__ln">a = 1</div></div>' +
        '<button type="button" class="ac__reveal" data-ac-reveal aria-controls="ac-x-s1">第 1 步：加一 · 点击显示</button>' +
        '<div class="ac__seg" data-step="1" id="ac-x-s1" tabindex="-1"><div class="ac__ln">b = a + 1</div></div>' +
        '<button type="button" class="ac__reveal" data-ac-reveal aria-controls="ac-x-s2">第 2 步 · 点击显示</button>' +
        '<div class="ac__seg" data-step="2" id="ac-x-s2" tabindex="-1"><div class="ac__ln">c = b</div></div>',
    );
  });
  it('escapes HTML in step titles', () => {
    const p = parseAnnotatedCode('a = 1\n# @step:1 x <&"\nb = 2');
    const html = renderCodeHtml(p, plain(p.code), note, 'ac-x');
    expect(html).toContain('第 1 步：x &lt;&amp;&quot; · 点击显示');
    expect(html).not.toContain('x <&"');
  });
  it('rejects tokens that do not match the code lines', () => {
    const p = parseAnnotatedCode('a = 1\nb = 2');
    expect(() => renderCodeHtml(p, plain('a = 1'), note, 'x')).toThrow('1 token lines for 2 code lines');
  });
});

describe('tokenizeCode', () => {
  it('returns one token list per line with light and dark colors', async () => {
    const tokens = await tokenizeCode('def f():\n\n    return 1', 'python');
    expect(tokens).toHaveLength(3);
    expect(tokens[1]).toEqual([]);
    expect(tokens[0][0]).toEqual({ content: 'def', color: expect.stringMatching(/^#[0-9A-F]{6}$/i), dark: expect.stringMatching(/^#[0-9A-F]{6}$/i) });
    expect(tokens[2].map((t) => t.content).join('')).toBe('    return 1');
  });
  it('produces colored spans through renderCodeHtml', async () => {
    const p = parseAnnotatedCode('return 1');
    const html = renderCodeHtml(p, await tokenizeCode(p.code, 'python'), note, 'x');
    expect(html).toMatch(/<span style="color:#[0-9A-F]{6};--shiki-dark:#[0-9A-F]{6}">return<\/span>/i);
  });
});
