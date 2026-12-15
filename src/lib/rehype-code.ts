import type { Element, ElementContent, Root } from 'hast';
import { bundledLanguages, codeToHast, type BundledLanguage } from 'shiki';
import { visit } from 'unist-util-visit';
import { CODE_THEMES } from './code-tokens';

function textOf(node: ElementContent): string {
  if (node.type === 'text') return node.value;
  if (node.type === 'element') return node.children.map(textOf).join('');
  return '';
}

/**
 * 题目答案里的 ```lang 代码块用 Shiki 上色，输出和 MDX 正文的代码块一样（class="astro-code"，亮 / 暗双主题），
 * 共用 global.css 里的暗色规则。没写语言或语言不认识的代码块保持原样；语言名不分大小写，也认别名（如 py）。
 */
export function rehypeCode() {
  return async (tree: Root) => {
    const jobs: Promise<void>[] = [];
    visit(tree, 'element', (node: Element, index, parent) => {
      if (node.tagName !== 'pre' || !parent || index === undefined) return;
      const code = node.children[0];
      if (!code || code.type !== 'element' || code.tagName !== 'code') return;
      const classes = (code.properties.className as string[] | undefined) ?? [];
      const raw = classes.map(String).find((c) => c.startsWith('language-'))?.slice('language-'.length);
      if (!raw) return;
      const lang = raw.toLowerCase();
      if (!Object.hasOwn(bundledLanguages, lang)) return;
      const text = textOf(code).replace(/\n$/, '');
      jobs.push(
        codeToHast(text, { lang: lang as BundledLanguage, themes: CODE_THEMES }).then((root) => {
          const pre = root.children[0] as Element;
          // Shiki 把 class 写成字符串属性 class；合并成 className 并加上 astro-code
          const shikiClasses = String(pre.properties.class ?? '').split(' ').filter(Boolean);
          delete pre.properties.class;
          pre.properties.className = ['astro-code', ...shikiClasses];
          pre.properties.dataLanguage = lang;
          parent.children[index] = pre;
        }),
      );
    });
    await Promise.all(jobs);
  };
}
