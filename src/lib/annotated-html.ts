import type { CodeToken } from './code-tokens';
import type { CodeLine, NoteKind, ParsedCode } from './annotations';

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

const MARK: Record<NoteKind, { icon: string; label: string }> = {
  warn: { icon: '⚠️', label: '易错点' },
  ask: { icon: '💡', label: '面试追问' },
};

function tokenHtml(t: CodeToken): string {
  if (!t.color) return esc(t.content);
  const dark = t.dark ? `;--shiki-dark:${t.dark}` : '';
  return `<span style="color:${t.color}${dark}">${esc(t.content)}</span>`;
}

/**
 * 把解析结果和 Shiki token 拼成 AnnotatedCode 的内部 HTML。
 * tokens 必须和 parsed.code 逐行对应；noteHtml 把说明文字变成 HTML；id 是这段代码的唯一前缀。
 * 结构：每一步一个 .ac__seg[data-step]，每行一个 .ac__ln（有 @hl 时带 data-hl），
 * 行尾是 ⚠️ / 💡 按钮，说明是紧跟在行后的 .ac__note[hidden]；n ≥ 1 的步前面有一个 .ac__reveal 按钮（自测模式用）。
 */
export function renderCodeHtml(parsed: ParsedCode, tokens: CodeToken[][], noteHtml: (text: string) => string, id: string): string {
  const total = parsed.steps.reduce((n, s) => n + s.lines.length, 0);
  if (tokens.length !== total) throw new Error(`renderCodeHtml: ${tokens.length} token lines for ${total} code lines`);
  let row = 0;
  let noteId = 0;
  const line = (l: CodeLine): string => {
    const toks = tokens[row++].map(tokenHtml).join('');
    const notes = l.notes.map((n) => ({ ...n, id: `${id}-n${noteId++}` }));
    const marks = notes
      .map((n) => `<button type="button" class="ac__mark ac__mark--${n.kind}" data-ac-mark aria-expanded="false" aria-controls="${n.id}" aria-label="${MARK[n.kind].label}">${MARK[n.kind].icon}</button>`)
      .join('');
    const hl = l.hl ? ` data-hl="${esc(l.hl)}"` : '';
    const body = notes.map((n) => `<div class="ac__note ac__note--${n.kind}" id="${n.id}" hidden>${noteHtml(n.text)}</div>`).join('');
    return `<div class="ac__ln"${hl}>${toks}${marks}</div>${body}`;
  };
  return parsed.steps
    .filter((s) => s.lines.length > 0)
    .map((s) => {
      const lines = s.lines.map(line).join('');
      if (s.n === 0) return `<div class="ac__seg" data-step="0">${lines}</div>`;
      const label = s.title ? `第 ${s.n} 步：${esc(s.title)} · 点击显示` : `第 ${s.n} 步 · 点击显示`;
      return `<button type="button" class="ac__reveal" data-ac-reveal aria-controls="${id}-s${s.n}">${label}</button><div class="ac__seg" data-step="${s.n}" id="${id}-s${s.n}" tabindex="-1">${lines}</div>`;
    })
    .join('');
}
