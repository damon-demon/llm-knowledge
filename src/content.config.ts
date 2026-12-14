import { defineCollection } from 'astro:content';
import { file, glob } from 'astro/loaders';
import { z } from 'astro/zod';
import { GROUP_IDS, QUESTION_TYPES } from './lib/types';

const modules = defineCollection({
  loader: file('src/content/modules.yaml'),
  schema: z.object({
    name: z.string().min(1),
    group: z.enum(GROUP_IDS),
    order: z.number().int(),
    description: z.string().min(1),
    highlights: z.array(z.string().min(1)).min(1).max(3),
  }),
});

const question = z.object({
  id: z.string().regex(/^[a-z0-9]+(-[a-z0-9]+)*$/),
  type: z.enum(QUESTION_TYPES),
  q: z.string().min(1),
  a: z.string().min(1),
});

const topics = defineCollection({
  loader: glob({
    base: './src/content/topics',
    pattern: '**/*.mdx',
    // id = 文件名（不含扩展名），全站唯一
    generateId: ({ entry }) => entry.split('/').pop()!.replace(/\.mdx$/, ''),
  }),
  schema: z.object({
    title: z.string().min(1),
    module: z.string().min(1),
    order: z.number().int(),
    summary: z.string().min(1),
    keyPoints: z.array(z.string().min(1)).min(3).max(5),
    stats: z.array(z.object({ value: z.string().min(1), label: z.string().min(1) })).max(3).default([]),
    questions: z.array(question).min(3),
    related: z.array(z.string()).default([]),
    papers: z
      .array(
        z.object({
          title: z.string().min(1),
          arxiv: z.string().optional(),
          url: z.string().url().optional(),
          year: z.number().int(),
        }),
      )
      .default([]),
    reviewed: z.boolean(),
    updated: z.coerce.date(),
  }),
});

export const collections = { modules, topics };
