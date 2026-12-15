import { visit } from 'unist-util-visit';
import type { Element, ElementContent, Root } from 'hast';
import { findSection, formatLabel } from './sections';

function textOf(node: Element | ElementContent): string {
  if (node.type === 'text') return node.value;
  if (node.type === 'element') return node.children.map(textOf).join('');
  return '';
}

/**
 * 给标准章节的 h2 加 data-label / data-n / data-key（样式里用 ::before 显示编号、::after 显示英文标签），
 * 不改动标题文字，因此不影响 heading id 和目录。
 */
export function rehypeSectionLabels() {
  return (tree: Root) => {
    visit(tree, 'element', (node: Element) => {
      if (node.tagName !== 'h2') return;
      const s = findSection(textOf(node));
      if (s) node.properties = { ...node.properties, dataLabel: formatLabel(s), dataN: s.n, dataKey: s.key };
    });
  };
}
