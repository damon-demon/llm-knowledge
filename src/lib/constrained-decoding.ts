/**
 * constrained-decoding「图示」：玩具语法 {"n": 后接一个或多个数字再接 }，10 个 token 的玩具词表（示意）。
 * 语法写成按字符走的确定有限自动机：状态 0 到 7，7 是接受状态。每个 token 从某个状态起按字符走一遍，走得通就在这个状态下合法；
 * 结束符只在接受状态合法。和 solutions/inference/constrained_decoding.py 是同一套算法。
 */
import { softmax } from './attention';

export const CD_STATES = 8;
export const CD_START = 0;
export const CD_ACCEPT = 7;
const DIGITS = '0123456789';

/** 按字符走一步，走不通返回 null */
export function cdNext(state: number, ch: string): number | null {
  const fixed: Record<number, string> = { 0: '{', 1: '"', 2: 'n', 3: '"', 4: ':' };
  if (state in fixed) return ch === fixed[state] ? state + 1 : null;
  if (state === 5) return DIGITS.includes(ch) ? 6 : null;
  if (state === 6) return DIGITS.includes(ch) ? 6 : ch === '}' ? 7 : null;
  return null;
}

/** 状态之间的边，图上按这个画：5 → 6 和 6 的自环是「数字」 */
export const CD_EDGES: readonly { from: number; to: number; label: string }[] = [
  { from: 0, to: 1, label: '{' },
  { from: 1, to: 2, label: '"' },
  { from: 2, to: 3, label: 'n' },
  { from: 3, to: 4, label: '"' },
  { from: 4, to: 5, label: ':' },
  { from: 5, to: 6, label: '数字' },
  { from: 6, to: 6, label: '数字' },
  { from: 6, to: 7, label: '}' },
];

/** 10 个 token；null 是结束符 */
export const CD_VOCAB: readonly (string | null)[] = ['{', '{"', 'n', '"', '":', ':', '1', '17', '}', null];
export const CD_EOS = 9;
export const cdLabel = (t: number): string => CD_VOCAB[t] ?? '结束';

/** 一个 token 从 state 起按字符走，走完到哪个状态；中途走不通返回 null */
export function cdWalk(state: number, text: string): number | null {
  let s: number | null = state;
  for (const ch of text) {
    s = cdNext(s, ch);
    if (s === null) return null;
  }
  return s;
}

/** 每个状态下合法的 token 和走到的状态（Outlines 的索引：解码前算好，每一步只查表） */
export function cdIndex(): Map<number, number>[] {
  const index: Map<number, number>[] = [];
  for (let s = 0; s < CD_STATES; s++) {
    const m = new Map<number, number>();
    CD_VOCAB.forEach((text, t) => {
      if (text === null) {
        if (s === CD_ACCEPT) m.set(t, s);
      } else {
        const n = cdWalk(s, text);
        if (n !== null) m.set(t, n);
      }
    });
    index.push(m);
  }
  return index;
}

const ALPHABET = ['{', '"', 'n', ':', '}', ...DIGITS];

/** 从 state 起只有一条路可走的那段字符，和走完到的状态（jump-forward 直接拼上的部分）；接受状态和有分叉的状态停下 */
export function cdForced(state: number): { text: string; to: number } {
  let s = state;
  let text = '';
  while (s !== CD_ACCEPT) {
    const outs = ALPHABET.filter((ch) => cdNext(s, ch) !== null);
    if (outs.length !== 1) break;
    text += outs[0];
    s = cdNext(s, outs[0])!;
  }
  return { text, to: s };
}

/** 按词表把一段强制的文字重新分词：每次取这个状态下合法、又是剩下文字开头的最长 token */
export function cdTokenize(state: number, text: string): number[] {
  const index = cdIndex();
  const out: number[] = [];
  let s = state;
  let rest = text;
  while (rest.length > 0) {
    let best = -1;
    for (const t of index[s].keys()) {
      const v = CD_VOCAB[t];
      if (v !== null && rest.startsWith(v) && (best < 0 || v.length > (CD_VOCAB[best] as string).length)) best = t;
    }
    if (best < 0) throw new Error(`cdTokenize: no token fits "${rest}" at state ${s}`);
    out.push(best);
    s = index[s].get(best)!;
    rest = rest.slice((CD_VOCAB[best] as string).length);
  }
  return out;
}

/** 第 ② 步：模型在状态 0 给 10 个 token 的 logit（编的），最大的是不合法的 " */
export const CD_LOGITS0: readonly number[] = [1, 2, -1, 2.5, 0, -1.5, 0.5, -0.5, -1, -2];

/** 加 mask：不合法的 logit 记成 -Infinity，再 softmax */
export function cdMasked(state: number, logits: readonly number[]): number[] {
  const legal = cdIndex()[state];
  return softmax(logits.map((z, t) => (legal.has(t) ? z : -Infinity)));
}

/**
 * 第 ⑤ 步：状态 5（{"n": 之后）模型给 " 0.6、1 0.3、17 0.1（想写成字符串 "17"）；
 * 写了 1 以后 } 0.5，写了 17 以后 } 0.9，其余的概率都给了不合法的 token（数字合法，模型给 0）；写完 } 以后两边给结束符的概率一样。
 */
export const CD_P5: readonly number[] = [0, 0, 0, 0.6, 0, 0, 0.3, 0.1, 0, 0];
export const CD_CLOSE = { 6: 0.5, 7: 0.9 } as const;

/** 两个完整输出 {"n":1} 和 {"n":17}：每一步 mask 再重新归一化，和按「输出合乎语法」条件化以后的概率 */
export function cdDistortion(): { masked: [number, number]; conditioned: [number, number] } {
  const m = cdMasked(5, CD_P5.map((p) => (p > 0 ? Math.log(p) : -Infinity)));
  // 写了 1 或 17 以后，合法的只有数字和 }，模型给数字的概率是 0，mask 以后 } 是 1
  const masked: [number, number] = [m[6], m[7]];
  const joint = [CD_P5[6] * CD_CLOSE[6], CD_P5[7] * CD_CLOSE[7]];
  const z = joint[0] + joint[1];
  return { masked, conditioned: [joint[0] / z, joint[1] / z] };
}

export const fmt3 = (x: number): string => x.toFixed(3);

/** 几何（viewBox 320 × 176）：上面是自动机，8 个状态排成一行，下面一行是已经解码的 token 跨过哪几个状态；中间是 10 个 token；最下面第 ②、⑤ 步画概率的柱，第 ①、③、④ 步画索引 */
export const CD = { W: 320, H: 176, SX0: 22, SX: 39, SY: 30, R: 8, SPAN_Y: 42, SPAN_H: 11, CHIP_X0: 18, CHIP: 30, CHIP_W: 28, CHIP_Y: 62, CHIP_H: 15, BAR_Y0: 164, BAR_H: 72, BAR: 8, GRID_Y0: 86, GRID: 10 } as const;
export const cdSx = (s: number): number => CD.SX0 + CD.SX * s;
export const cdChipX = (t: number): number => CD.CHIP_X0 + CD.CHIP * t;
export const cdChipCx = (t: number): number => cdChipX(t) + CD.CHIP_W / 2;
export const cdBarY = (p: number): number => CD.BAR_Y0 - p * CD.BAR_H;
