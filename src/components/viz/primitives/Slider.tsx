interface Props {
  label: string;
  min: number;
  max: number;
  step?: number;
  value: number;
  /** 滑块右边显示的当前值 */
  display: string;
  onChange: (value: number) => void;
}

/** 参数滑块：手机上占满整行 */
export function Slider({ label, min, max, step = 1, value, display, onChange }: Props) {
  return (
    <div className="viz-slider">
      <label className="viz-slider__label">
        <span>{label}</span>
        <input type="range" min={min} max={max} step={step} value={value} aria-valuetext={display} onChange={(e) => onChange(Number(e.currentTarget.value))} />
      </label>
      <output className="viz-slider__value mono" aria-hidden="true">{display}</output>
    </div>
  );
}
