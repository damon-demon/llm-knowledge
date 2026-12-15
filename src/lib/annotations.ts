/** ⚠️ 易错点 / 💡 面试追问 */
export type NoteKind = 'warn' | 'ask';

export interface CodeNote {
  kind: NoteKind;
  /** 说明文字（行内 Markdown） */
  text: string;
}

export interface CodeLine {
  /** 显示的代码（标注已去掉） */
  text: string;
  /** # @hl:<key> 的 key */
  hl: string | null;
  /** 挂在这一行上的 ⚠️ / 💡 说明 */
  notes: CodeNote[];
}

export interface CodeStep {
  /** 0 表示第一个 # @step 之前的代码（始终显示）；之后依次是 1, 2, 3… */
  n: number;
  /** # @step:<n> 后面的说明 */
  title: string;
  lines: CodeLine[];
}

export interface ParsedCode {
  /** 第一项总是 n = 0 */
  steps: CodeStep[];
  /** 显示的全部代码，按行用 \n 连接：语法高亮和"复制代码"都用它 */
  code: string;
}

const REGION = /^\s*#\s*@region:([A-Za-z0-9_-]+)\s*$/;
const END_REGION = /^\s*#\s*@endregion\s*$/;
const STEP = /^\s*#\s*@step:(\d+)\s*(.*)$/;
const NOTE = /^\s*#\s*(⚠️?|💡)\s*(.*)$/u;
const HL_TAIL = /\s+@hl:([A-Za-z0-9_-]+)\s*$/;
const DIRECTIVE = /#\s*@([A-Za-z_]+)/;
const KNOWN = new Set(['region', 'endregion', 'step', 'hl']);

interface Region {
  name: string;
  start: number;
  end: number;
}

function findRegions(lines: string[], file: string): Region[] {
  const regions: Region[] = [];
  let open: { name: string; start: number } | null = null;
  lines.forEach((line, i) => {
    const m = REGION.exec(line);
    if (m) {
      if (open) throw new Error(`${file}:${i + 1}: region "${m[1]}" starts inside region "${open.name}" (regions cannot nest)`);
      if (regions.some((r) => r.name === m[1])) throw new Error(`${file}:${i + 1}: duplicate region "${m[1]}"`);
      open = { name: m[1], start: i };
    } else if (END_REGION.test(line)) {
      if (!open) throw new Error(`${file}:${i + 1}: @endregion without a matching @region`);
      regions.push({ name: open.name, start: open.start, end: i });
      open = null;
    }
  });
  if (open) throw new Error(`${file}: region "${(open as { name: string }).name}" is never closed with # @endregion`);
  return regions;
}

const isBlank = (l: CodeLine) => l.text.trim() === '';

/**
 * 解析 solutions/ 里的标注语法（见设计文档 5.3）：
 * - `# @region:<name>` … `# @endregion`：只取这一段；不传 region 时取整个文件。标注行本身不显示。
 * - `# @step:<n> 说明`：单独一行，从这里开始是第 n 步（n 从 1 起连续编号），自测模式下分段揭示。
 * - 行尾 `# @hl:<key>`（可以跟在普通注释后面）：这一行和 data-hl="<key>" 的元素联动高亮。
 * - 单独一行的 `# ⚠️ 说明` / `# 💡 说明`：挂到下一行非空代码上（后面没有代码时挂到上一行）。
 * 结果去掉公共缩进和首尾空行。任何格式错误都抛异常，让构建失败。
 */
export function parseAnnotatedCode(source: string, region?: string, file = 'source'): ParsedCode {
  const all = source.replace(/\r\n?/g, '\n').split('\n');
  const regions = findRegions(all, file);
  let body = all;
  if (region !== undefined) {
    const r = regions.find((x) => x.name === region);
    if (!r) throw new Error(`${file}: region "${region}" not found`);
    body = all.slice(r.start + 1, r.end);
  }
  body = body.filter((l) => !REGION.test(l) && !END_REGION.test(l));

  const steps: CodeStep[] = [{ n: 0, title: '', lines: [] }];
  let pending: CodeNote[] = [];
  let lastCode: CodeLine | null = null;

  for (const raw of body) {
    const step = STEP.exec(raw);
    if (step) {
      const n = Number(step[1]);
      const expected = steps[steps.length - 1].n + 1;
      if (n !== expected) throw new Error(`${file}: expected "# @step:${expected}", got "# @step:${n}"`);
      steps.push({ n, title: step[2].trim(), lines: [] });
      continue;
    }
    const note = NOTE.exec(raw);
    if (note) {
      const text = note[2].trim();
      if (!text) throw new Error(`${file}: empty ${note[1]} note`);
      pending.push({ kind: note[1] === '💡' ? 'ask' : 'warn', text });
      continue;
    }
    let text = raw.trimEnd();
    let hl: string | null = null;
    const tail = HL_TAIL.exec(text);
    if (tail) {
      const before = text.slice(0, tail.index);
      if (!before.includes('#')) throw new Error(`${file}: "@hl:${tail[1]}" must be inside a # comment`);
      hl = tail[1];
      text = before.replace(/\s*#\s*$/, '').trimEnd();
      if (text.trim() === '') throw new Error(`${file}: "@hl:${hl}" goes at the end of a code line, not on its own line`);
    }
    const directive = DIRECTIVE.exec(text);
    if (directive) {
      const name = directive[1];
      if (!KNOWN.has(name)) throw new Error(`${file}: unknown annotation "@${name}" in: ${raw.trim()}`);
      throw new Error(`${file}: misplaced "@${name}" (@hl goes at the end of a line, @step / @region on their own line) in: ${raw.trim()}`);
    }
    const line: CodeLine = { text, hl, notes: [] };
    if (!isBlank(line)) {
      line.notes = pending;
      pending = [];
      lastCode = line;
    }
    steps[steps.length - 1].lines.push(line);
  }
  if (pending.length > 0) {
    if (!lastCode) throw new Error(`${file}: notes without any code line`);
    lastCode.notes.push(...pending);
  }

  const lines = steps.flatMap((s) => s.lines);
  const code = lines.filter((l) => !isBlank(l));
  if (code.length === 0) throw new Error(`${file}: no code to show${region ? ` in region "${region}"` : ''}`);
  for (const s of steps.slice(1)) {
    if (!s.lines.some((l) => !isBlank(l))) throw new Error(`${file}: step ${s.n} has no code`);
  }

  const indent = Math.min(...code.map((l) => /^[ \t]*/.exec(l.text)![0].length));
  for (const l of lines) l.text = isBlank(l) ? '' : l.text.slice(indent);

  // 去掉开头和结尾的空行（步与步之间的空行保留）
  for (const s of steps) {
    while (s.lines.length > 0 && isBlank(s.lines[0])) s.lines.shift();
    if (s.lines.length > 0) break;
  }
  const last = steps[steps.length - 1].lines;
  while (last.length > 0 && isBlank(last[last.length - 1])) last.pop();

  return { steps, code: steps.flatMap((s) => s.lines.map((l) => l.text)).join('\n') };
}
