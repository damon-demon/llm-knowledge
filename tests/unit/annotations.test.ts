import { describe, expect, it } from 'vitest';
import { parseAnnotatedCode } from '../../src/lib/annotations';

const src = (...lines: string[]) => lines.join('\n');
const texts = (code: ReturnType<typeof parseAnnotatedCode>) => code.steps.map((s) => s.lines.map((l) => l.text));

describe('parseAnnotatedCode: regions', () => {
  const file = src('import torch', '', '# @region:main', 'def f(x):', '    return x', '# @endregion', '', '# @region:other', 'y = 1', '# @endregion');
  it('shows only the selected region, without the markers', () => {
    expect(parseAnnotatedCode(file, 'main').code).toBe('def f(x):\n    return x');
    expect(parseAnnotatedCode(file, 'other').code).toBe('y = 1');
  });
  it('shows the whole file without any region markers when no region is given', () => {
    expect(parseAnnotatedCode(file).code).toBe('import torch\n\ndef f(x):\n    return x\n\ny = 1');
  });
  it('rejects missing, unclosed, nested and duplicate regions', () => {
    expect(() => parseAnnotatedCode(file, 'nope', 'a.py')).toThrow('a.py: region "nope" not found');
    expect(() => parseAnnotatedCode(src('# @region:a', 'x = 1'), 'a', 'a.py')).toThrow('region "a" is never closed');
    expect(() => parseAnnotatedCode(src('# @region:a', '# @region:b', '# @endregion', '# @endregion'), 'a')).toThrow('cannot nest');
    expect(() => parseAnnotatedCode(src('# @region:a', 'x', '# @endregion', '# @region:a', 'y', '# @endregion'), 'a')).toThrow('duplicate region "a"');
    expect(() => parseAnnotatedCode(src('x = 1', '# @endregion'))).toThrow('@endregion without a matching @region');
  });
  it('removes the common indentation and blank lines at both ends', () => {
    const code = parseAnnotatedCode(src('class A:', '    # @region:m', '', '    def f(self):', '        return 1', '', '    # @endregion'), 'm');
    expect(code.code).toBe('def f(self):\n    return 1');
  });
});

describe('parseAnnotatedCode: @hl', () => {
  it('reads a trailing key and strips it, dropping a comment that becomes empty', () => {
    const code = parseAnnotatedCode(src('B, H = q.shape  # @hl:q', 'k = k.repeat_interleave(2, dim=1)  # (B, H, T, D) @hl:expand', 'x = 1'));
    expect(code.steps[0].lines).toEqual([
      { text: 'B, H = q.shape', hl: 'q', notes: [] },
      { text: 'k = k.repeat_interleave(2, dim=1)  # (B, H, T, D)', hl: 'expand', notes: [] },
      { text: 'x = 1', hl: null, notes: [] },
    ]);
  });
  it('rejects @hl outside a comment, misplaced annotations and unknown ones', () => {
    expect(() => parseAnnotatedCode('x = 1 @hl:a')).toThrow('must be inside a # comment');
    expect(() => parseAnnotatedCode('x = 1  # @hl:a 说明')).toThrow('misplaced "@hl"');
    expect(() => parseAnnotatedCode('x = 1  # @step:1')).toThrow('misplaced "@step"');
    expect(() => parseAnnotatedCode('x = 1  # @highlight:a')).toThrow('unknown annotation "@highlight"');
  });
  it('leaves decorators and ordinary comments alone', () => {
    expect(parseAnnotatedCode(src('@torch.no_grad()', 'def f():  # (B, T, D)', '    pass')).code).toBe('@torch.no_grad()\ndef f():  # (B, T, D)\n    pass');
  });
});

describe('parseAnnotatedCode: notes', () => {
  it('attaches ⚠️ and 💡 lines to the next non-blank code line', () => {
    const code = parseAnnotatedCode(src('a = 1', '# ⚠️ 别用 `repeat`', '', '# 💡 为什么？', 'b = 2'));
    expect(code.code).toBe('a = 1\n\nb = 2');
    expect(code.steps[0].lines[2].notes).toEqual([
      { kind: 'warn', text: '别用 `repeat`' },
      { kind: 'ask', text: '为什么？' },
    ]);
    expect(code.steps[0].lines[0].notes).toEqual([]);
  });
  it('accepts ⚠ without the emoji variation selector', () => {
    expect(parseAnnotatedCode(src('# ⚠ 注意', 'a = 1')).steps[0].lines[0].notes).toEqual([{ kind: 'warn', text: '注意' }]);
  });
  it('attaches trailing notes to the last code line', () => {
    expect(parseAnnotatedCode(src('a = 1', '# 💡 追问')).steps[0].lines[0].notes).toEqual([{ kind: 'ask', text: '追问' }]);
  });
  it('rejects empty notes and notes without code', () => {
    expect(() => parseAnnotatedCode(src('# ⚠️', 'a = 1'))).toThrow('empty');
    expect(() => parseAnnotatedCode('# 💡 只有说明')).toThrow('notes without any code line');
  });
});

describe('parseAnnotatedCode: steps', () => {
  const file = src('def f(x):', '    # @step:1 先加一', '    y = x + 1', '', '    # @step:2 再乘二', '    return y * 2');
  it('splits the code into step 0 and numbered steps with titles', () => {
    const code = parseAnnotatedCode(file);
    expect(code.steps.map((s) => [s.n, s.title])).toEqual([
      [0, ''],
      [1, '先加一'],
      [2, '再乘二'],
    ]);
    expect(texts(code)).toEqual([['def f(x):'], ['    y = x + 1', ''], ['    return y * 2']]);
    expect(code.code).toBe('def f(x):\n    y = x + 1\n\n    return y * 2');
  });
  it('requires consecutive step numbers starting at 1, each with code', () => {
    expect(() => parseAnnotatedCode(src('# @step:2', 'a = 1'))).toThrow('expected "# @step:1", got "# @step:2"');
    expect(() => parseAnnotatedCode(src('# @step:1', 'a = 1', '# @step:1', 'b = 2'))).toThrow('expected "# @step:2"');
    expect(() => parseAnnotatedCode(src('a = 1', '# @step:1', ''))).toThrow('step 1 has no code');
  });
  it('rejects an @hl on its own line', () => {
    expect(() => parseAnnotatedCode(src('a = 1', '# @hl:kv', 'b = 2'), undefined, 'f.py')).toThrow('"@hl:kv" goes at the end of a code line, not on its own line');
  });
  it('trims blank lines at the start of the shown code even when step 0 is empty', () => {
    expect(parseAnnotatedCode('# @step:1 t\n\na = 1').code).toBe('a = 1');
  });
  it('keeps step 0 empty when the code starts with a step', () => {
    const code = parseAnnotatedCode(src('# @step:1', 'a = 1'));
    expect(code.steps[0].lines).toEqual([]);
    expect(code.steps[1].lines.map((l) => l.text)).toEqual(['a = 1']);
  });
});

describe('parseAnnotatedCode: the GQA solution', () => {
  it('parses the real file', async () => {
    const { readFileSync } = await import('node:fs');
    const code = parseAnnotatedCode(readFileSync('solutions/transformer/attention_variants.py', 'utf8'), 'main', 'solutions/transformer/attention_variants.py');
    expect(code.steps.map((s) => s.n)).toEqual([0, 1, 2]);
    expect(code.code).not.toMatch(/@hl|@step|@region|⚠|💡/);
    const hl = code.steps.flatMap((s) => s.lines).filter((l) => l.hl).map((l) => l.hl);
    expect(hl).toEqual(['q', 'kv', 'expand', 'expand']);
  });
});
