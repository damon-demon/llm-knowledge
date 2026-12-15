import { useState, type ReactNode } from 'react';
import { clampStep } from '../../lib/viz-layout';

export interface StepDef {
  title: string;
  caption?: string;
}

interface Props {
  /** 读屏用的整体说明 */
  label: string;
  steps: StepDef[];
  /** 按当前步（从 0 开始）画图 */
  children: (step: number) => ReactNode;
}

/** 分步动画：只用"上一步 / 下一步"切换，不自动播放；焦点在组件内时也可以用 ← / → */
export function Stepper({ label, steps, children }: Props) {
  const [i, setI] = useState(0);
  if (steps.length === 0) throw new Error(`Stepper "${label}": steps is empty`);
  const go = (d: number) => setI((cur) => clampStep(cur + d, steps.length));
  const s = steps[i];
  return (
    <figure
      className="viz-stepper"
      aria-label={label}
      onKeyDown={(e) => {
        if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
        if ((e.target as Element).closest('input, select, textarea, [contenteditable]')) return;
        if (e.key === 'ArrowLeft') {
          e.preventDefault();
          go(-1);
        }
        if (e.key === 'ArrowRight') {
          e.preventDefault();
          go(1);
        }
      }}
    >
      <div className="viz-stepper__stage" data-step={i}>
        {children(i)}
      </div>
      <figcaption className="viz-stepper__cap" aria-live="polite">
        <span className="viz-stepper__count mono">
          {i + 1} / {steps.length}
        </span>
        <strong className="viz-stepper__title">{s.title}</strong>
        {s.caption && <span className="viz-stepper__text">{s.caption}</span>}
      </figcaption>
      <div className="viz-stepper__nav">
        <button type="button" className="btn" onClick={() => go(-1)} aria-disabled={i === 0 ? 'true' : undefined}>
          ← 上一步
        </button>
        <button type="button" className="btn btn--primary" onClick={() => go(1)} aria-disabled={i === steps.length - 1 ? 'true' : undefined}>
          下一步 →
        </button>
      </div>
    </figure>
  );
}
