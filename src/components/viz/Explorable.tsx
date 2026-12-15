import { useState, type ReactNode } from 'react';
import { Slider } from './primitives/Slider';

export interface ParamDef {
  key: string;
  label: string;
  min: number;
  max: number;
  step?: number;
  initial: number;
  /** 滑块右边显示的文字；不传时显示数值本身 */
  format?: (value: number) => string;
}

interface Props {
  label: string;
  params: ParamDef[];
  /** 按当前参数画图 */
  children: (values: Record<string, number>) => ReactNode;
}

/** 参数滑块 + 随参数变化的图 */
export function Explorable({ label, params, children }: Props) {
  const [values, setValues] = useState<Record<string, number>>(() => Object.fromEntries(params.map((p) => [p.key, p.initial])));
  return (
    <figure className="viz-explorable" aria-label={label}>
      <div className="viz-explorable__stage">{children(values)}</div>
      <div className="viz-explorable__controls">
        {params.map((p) => (
          <Slider
            key={p.key}
            label={p.label}
            min={p.min}
            max={p.max}
            step={p.step}
            value={values[p.key]}
            display={p.format ? p.format(values[p.key]) : String(values[p.key])}
            onChange={(v) => setValues((cur) => ({ ...cur, [p.key]: v }))}
          />
        ))}
      </div>
    </figure>
  );
}
