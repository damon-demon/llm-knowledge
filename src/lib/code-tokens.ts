import { codeToTokens, type BundledLanguage } from 'shiki';

/** 和 astro.config.ts 的 shikiConfig 一致：亮色 / 暗色两套主题 */
export const CODE_THEMES = { light: 'github-light', dark: 'github-dark' } as const;

/** 一个语法高亮片段：color 是亮色主题的颜色，dark 是暗色主题的颜色 */
export interface CodeToken {
  content: string;
  color?: string;
  dark?: string;
}

/** 用 Shiki 把代码切成每行一组的 token；行数和 code.split('\n') 相同 */
export async function tokenizeCode(code: string, lang: BundledLanguage): Promise<CodeToken[][]> {
  const { tokens } = await codeToTokens(code, { lang, themes: CODE_THEMES });
  return tokens.map((line) =>
    line.map((t) => ({ content: t.content, color: t.htmlStyle?.color, dark: t.htmlStyle?.['--shiki-dark'] })),
  );
}
