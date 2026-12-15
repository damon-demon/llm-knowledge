/** 图元配色，对应 src/styles/viz.css 里的 .viz-tone-*：muted 灰（不在讨论的部分）、accent 主色（当前讨论的部分），其余为语义色 */
export type Tone = 'muted' | 'accent' | 'warn' | 'ok' | 'latent';

export const toneClass = (tone: Tone): string => `viz-tone-${tone}`;
