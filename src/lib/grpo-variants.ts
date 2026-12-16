/**
 * grpo-variants「图示」：GRPO 目标拆成五项（基线、除以 std、长度聚合、概率比、clip），
 * Dr. GRPO、DAPO、GSPO、CISPO 各改了其中两项。每个面板按同样的顺序列出五项，改掉的那几项用警示色。
 */

export type GrvKind = 'drgrpo' | 'dapo' | 'gspo' | 'cispo';
export type GrvTerm = 'base' | 'std' | 'agg' | 'ratio' | 'clip';

export const GRV_KINDS: readonly GrvKind[] = ['drgrpo', 'dapo', 'gspo', 'cispo'];
export const GRV_TERMS: readonly GrvTerm[] = ['base', 'std', 'agg', 'ratio', 'clip'];

/** 面板左列的名字 */
export const GRV_LABEL: Record<GrvTerm, string> = { base: '基线', std: 'std', agg: '聚合', ratio: '比值', clip: 'clip' };

/** GRPO 原来的写法（ε = 0.2）；面板很窄，每一项不超过 14 个字符宽 */
export const GRPO_TERMS: Record<GrvTerm, string> = {
  base: 'r_i − mean(r)',
  std: '÷ std(r)',
  agg: '1/(G·|o_i|)',
  ratio: 'ρ_i,t token 级',
  clip: '[0.8, 1.2]',
};

/** 每种方法改掉的项和改成的写法；没列出的项和 GRPO 相同 */
export const GRV_CHANGES: Record<GrvKind, Partial<Record<GrvTerm, string>>> = {
  drgrpo: { std: '不除', agg: '1/(G·L_max)' },
  dapo: { agg: '1/Σ_j |o_j|', clip: '[0.8, 1.28]' },
  gspo: { ratio: 's_i 序列级', clip: 'clip(s_i)' },
  cispo: { agg: '1/Σ_j |o_j|', clip: 'sg(clip ρ)' },
};

export interface GrvRow {
  term: GrvTerm;
  text: string;
  /** 这一项被这种方法改掉了 */
  diff: boolean;
}

/** 一个面板的五行：按 GRV_TERMS 的顺序，改掉的项换成新写法 */
export function grvRows(kind: GrvKind): GrvRow[] {
  const changes = GRV_CHANGES[kind];
  return GRV_TERMS.map((term) => {
    const text = changes[term];
    return text === undefined ? { term, text: GRPO_TERMS[term], diff: false } : { term, text, diff: true };
  });
}
