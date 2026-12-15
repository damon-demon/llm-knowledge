import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import react from '@astrojs/react';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { rehypeSectionLabels } from './src/lib/rehype-section-labels';
import { rehypeGlossary } from './src/lib/rehype-glossary';
import { CODE_THEMES } from './src/lib/code-tokens';

const site = process.env.SITE_URL ?? 'http://localhost:4321';
const base = process.env.SITE_BASE ?? '/';

export default defineConfig({
  site,
  base,
  trailingSlash: 'always',
  prerenderConflictBehavior: 'error',
  integrations: [mdx(), react()],
  markdown: {
    processor: unified({
      remarkPlugins: [remarkMath],
      rehypePlugins: [rehypeKatex, rehypeSectionLabels, rehypeGlossary],
    }),
    shikiConfig: { themes: CODE_THEMES },
  },
});
