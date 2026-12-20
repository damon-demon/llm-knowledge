// chat-template 的 Stepper：一段两轮的对话怎样变成训练样本。示意的模板（不是哪个模型的）：
// 开头一个 <bos>，每条消息是「角色头 + 内容 + <eot>」，内容按空格切成 token；只有助手的内容和它的 <eot> 有标签，
// 别的位置是 -100（PyTorch 的 cross_entropy 默认跳过的值）。最后一步把 4 条长度不同的样本按顺序装进长 8 的行，
// 画出第 1 行的块对角因果掩码和每个样本从 0 重新数的位置编号。
// 和 solutions/sft-peft/chat_template.py 的 render、build_labels、pack、block_causal_mask 一一对应。

export type CtRole = 'system' | 'user' | 'assistant';
export type CtPart = 'bos' | 'header' | 'content' | 'eot';
export interface CtMessage {
  role: CtRole;
  /** 按空格切成 token */
  content: string;
}

export const CT_BOS = '<bos>';
export const CT_EOT = '<eot>';
export const CT_HEADER: Record<CtRole, string> = { system: '<系统>', user: '<用户>', assistant: '<助手>' };
export const CT_IGNORE = -100;

export const CT_MESSAGES: readonly CtMessage[] = [
  { role: 'system', content: '简短 回答' },
  { role: 'user', content: '法国 首都 ？' },
  { role: 'assistant', content: '巴黎 。' },
  { role: 'user', content: '德国 呢 ？' },
  { role: 'assistant', content: '柏林 。' },
];

export interface CtToken {
  text: string;
  /** <bos> 不属于哪条消息，是 null */
  role: CtRole | null;
  part: CtPart;
  /** 第几条消息（<bos> 是 -1） */
  msg: number;
}

/** 渲染：<bos>，然后每条消息是角色头、内容、<eot>；generation 为 true 时末尾再补一个助手的头（推理时用） */
export function ctRender(messages: readonly CtMessage[], generation = false): CtToken[] {
  const out: CtToken[] = [{ text: CT_BOS, role: null, part: 'bos', msg: -1 }];
  messages.forEach((m, k) => {
    if (!Object.hasOwn(CT_HEADER, m.role)) throw new Error(`unknown role ${m.role}`);
    out.push({ text: CT_HEADER[m.role], role: m.role, part: 'header', msg: k });
    for (const t of m.content.split(' ').filter((s) => s.length > 0)) out.push({ text: t, role: m.role, part: 'content', msg: k });
    out.push({ text: CT_EOT, role: m.role, part: 'eot', msg: k });
  });
  if (generation) out.push({ text: CT_HEADER.assistant, role: 'assistant', part: 'header', msg: messages.length });
  return out;
}

/** 有标签的位置：角色在 train 里、而且不是角色头（助手的头推理时由模板补上，不用模型写） */
export function ctLabelled(tokens: readonly CtToken[], train: readonly CtRole[] = ['assistant']): boolean[] {
  return tokens.map((t) => t.role !== null && train.includes(t.role) && t.part !== 'header');
}

/** 每个位置的标签：有标签的是 token 自己，其余是 -100 */
export function ctLabels(tokens: readonly CtToken[], train: readonly CtRole[] = ['assistant']): (string | number)[] {
  const keep = ctLabelled(tokens, train);
  return tokens.map((t, i) => (keep[i] ? t.text : CT_IGNORE));
}

/** 各角色的 token 数（<bos> 单独数） */
export function ctRoleCounts(tokens: readonly CtToken[]): { bos: number; system: number; user: number; assistant: number } {
  const c = { bos: 0, system: 0, user: 0, assistant: 0 };
  for (const t of tokens) c[t.role ?? 'bos'] += 1;
  return c;
}

function checkLengths(lengths: readonly number[], maxLen: number) {
  if (!(Number.isInteger(maxLen) && maxLen >= 1)) throw new Error(`max_len ${maxLen} must be a positive integer`);
  for (const n of lengths) {
    if (!(Number.isInteger(n) && n >= 1)) throw new Error(`length ${n} must be a positive integer`);
    if (n > maxLen) throw new Error(`a sample of ${n} tokens does not fit in max_len ${maxLen}`);
  }
}

/** 按顺序装行（next-fit）：放不下就开新的一行，不拆样本；返回每行装了哪几条样本（下标） */
export function ctPack(lengths: readonly number[], maxLen: number): number[][] {
  checkLengths(lengths, maxLen);
  const rows: number[][] = [];
  let cur: number[] = [];
  let used = 0;
  lengths.forEach((n, i) => {
    if (used + n > maxLen) {
      rows.push(cur);
      cur = [];
      used = 0;
    }
    cur.push(i);
    used += n;
  });
  if (cur.length > 0) rows.push(cur);
  return rows;
}

/** 不打包、每条补到 max_len：总格数和 padding 的格数 */
export function ctPadded(lengths: readonly number[], maxLen: number): { slots: number; pad: number } {
  checkLengths(lengths, maxLen);
  const slots = lengths.length * maxLen;
  return { slots, pad: slots - lengths.reduce((a, b) => a + b, 0) };
}

/** 打包以后：行数乘 max_len 是总格数，没装满的格是 padding */
export function ctPacked(lengths: readonly number[], maxLen: number): { rows: number; slots: number; pad: number } {
  const rows = ctPack(lengths, maxLen).length;
  const slots = rows * maxLen;
  return { rows, slots, pad: slots - lengths.reduce((a, b) => a + b, 0) };
}

function checkRow(lengths: readonly number[]) {
  if (lengths.length === 0 || lengths.some((n) => !(Number.isInteger(n) && n >= 1))) throw new Error(`lengths ${lengths.join(', ')} must be positive integers`);
}

/** 一行里每个位置属于第几条样本 */
export function ctDocs(lengths: readonly number[]): number[] {
  checkRow(lengths);
  return lengths.flatMap((n, d) => Array.from({ length: n }, () => d));
}

/** 块对角的因果掩码：第 i 个位置能看第 j 个，当且仅当同一条样本、而且 j ≤ i */
export function ctBlockMask(lengths: readonly number[]): boolean[][] {
  const doc = ctDocs(lengths);
  return doc.map((di, i) => doc.map((dj, j) => di === dj && j <= i));
}

/** 普通的因果掩码会多放进来的格子：j ≤ i、但不在同一条样本里 */
export function ctCross(lengths: readonly number[]): boolean[][] {
  const doc = ctDocs(lengths);
  return doc.map((di, i) => doc.map((dj, j) => di !== dj && j <= i));
}

/** 每条样本从 0 重新数的位置编号 */
export function ctPositions(lengths: readonly number[]): number[] {
  checkRow(lengths);
  return lengths.flatMap((n) => Array.from({ length: n }, (_, k) => k));
}

export const ctCount = (m: readonly (readonly boolean[])[]) => m.flat().filter(Boolean).length;

/** 第 5 步的玩具：4 条样本的长度，每行 8 个位置 */
export const CT_LENGTHS = [5, 3, 6, 2] as const;
export const CT_MAX_LEN = 8;
export const CT_NAMES = ['A', 'B', 'C', 'D'] as const;

/** 画板：第 1 到 4 步每条消息一行（左边是行名），第 5 步左边是两种排法、右边是第 1 行的掩码 */
export const CTX = {
  W: 400,
  H: 228,
  NAME_X: 40,
  X0: 48,
  COL: 64,
  CELL_W: 58,
  CELL_H: 22,
  ROW0: 12,
  ROW: 42,
  SLOT: 14,
  SLOT_IN: 12,
  MASK_X: 252,
  MASK_Y: 30,
} as const;

/** 第 r 条消息那一行、第 c 个格子的 x、y（r 从 0 数；第 0 行的第 0 格是 <bos>） */
export function ctxX(c: number): number {
  if (!(Number.isInteger(c) && c >= 0 && c < 5)) throw new Error(`cell ${c} out of range`);
  return CTX.X0 + c * CTX.COL;
}
export function ctxY(r: number): number {
  if (!(Number.isInteger(r) && r >= 0 && r < CT_MESSAGES.length)) throw new Error(`row ${r} out of range`);
  return CTX.ROW0 + r * CTX.ROW;
}

/** 把渲染好的 token 按消息分行：<bos> 放在第 0 行的最前面 */
export function ctRows(tokens: readonly CtToken[]): { token: CtToken; index: number }[][] {
  const rows: { token: CtToken; index: number }[][] = CT_MESSAGES.map(() => []);
  tokens.forEach((token, index) => {
    const r = token.msg < 0 ? 0 : token.msg;
    if (r >= rows.length) throw new Error(`token ${index} belongs to no row`);
    rows[r].push({ token, index });
  });
  return rows;
}
