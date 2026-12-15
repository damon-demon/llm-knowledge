// @vitest-environment jsdom
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { Stepper } from '../../src/components/viz/Stepper';
import { Explorable } from '../../src/components/viz/Explorable';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});
afterEach(() => {
  act(() => root.unmount());
  host.remove();
});

const button = (name: string) => [...host.querySelectorAll('button')].find((b) => b.textContent?.includes(name))!;

describe('Stepper', () => {
  const steps = [{ title: '第一步' }, { title: '第二步', caption: '说明' }, { title: '第三步' }];
  it('starts at the first step with 上一步 disabled', () => {
    act(() => root.render(<Stepper label="demo" steps={steps}>{(i) => <p className="fig">fig {i}</p>}</Stepper>));
    expect(host.querySelector('.fig')!.textContent).toBe('fig 0');
    expect(host.querySelector('.viz-stepper__count')!.textContent).toBe('1 / 3');
    expect(button('上一步').getAttribute('aria-disabled')).toBe('true');
    expect(button('下一步').getAttribute('aria-disabled')).toBeNull();
  });
  it('moves with the buttons and stops at both ends', () => {
    act(() => root.render(<Stepper label="demo" steps={steps}>{(i) => <p className="fig">fig {i}</p>}</Stepper>));
    act(() => button('下一步').click());
    expect(host.querySelector('.viz-stepper__title')!.textContent).toBe('第二步');
    expect(host.querySelector('.viz-stepper__text')!.textContent).toBe('说明');
    act(() => button('下一步').click());
    expect(host.querySelector('.fig')!.textContent).toBe('fig 2');
    expect(button('下一步').getAttribute('aria-disabled')).toBe('true');
    act(() => button('上一步').click());
    expect(host.querySelector('.viz-stepper__count')!.textContent).toBe('2 / 3');
  });
  it('moves with the arrow keys while focus is inside', () => {
    act(() => root.render(<Stepper label="demo" steps={steps}>{(i) => <p className="fig">fig {i}</p>}</Stepper>));
    const fig = button('下一步');
    act(() => { fig.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true })); });
    expect(host.querySelector('.fig')!.textContent).toBe('fig 1');
    act(() => { fig.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true })); });
    expect(host.querySelector('.fig')!.textContent).toBe('fig 0');
  });
  it('keeps focus on 下一步 after reaching the last step', () => {
    act(() => root.render(<Stepper label="demo" steps={steps}>{(i) => <p className="fig">fig {i}</p>}</Stepper>));
    const next = button('下一步');
    next.focus();
    act(() => next.click());
    act(() => next.click());
    act(() => next.click());
    expect(host.querySelector('.fig')!.textContent).toBe('fig 2');
    expect(document.activeElement).toBe(next);
  });
  it('ignores arrow keys with a modifier (Alt+ArrowLeft)', () => {
    act(() => root.render(<Stepper label="demo" steps={steps}>{(i) => <p className="fig">fig {i}</p>}</Stepper>));
    act(() => button('下一步').click());
    const next = button('下一步');
    act(() => { next.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', altKey: true, bubbles: true })); });
    expect(host.querySelector('.fig')!.textContent).toBe('fig 1');
  });
});

describe('Explorable', () => {
  it('renders sliders with formatted values and redraws on input', () => {
    act(() =>
      root.render(
        <Explorable label="demo" params={[{ key: 'p', label: '位置', min: 0, max: 8, initial: 2, format: (v) => `${v} 格` }]}>
          {(v) => <p className="fig">p = {v.p}</p>}
        </Explorable>,
      ),
    );
    const input = host.querySelector<HTMLInputElement>('input[type=range]')!;
    expect(input.value).toBe('2');
    expect(host.querySelector('output')!.textContent).toBe('2 格');
    act(() => {
      const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!;
      setter.call(input, '5');
      input.dispatchEvent(new Event('input', { bubbles: true }));
    });
    expect(host.querySelector('.fig')!.textContent).toBe('p = 5');
    expect(host.querySelector('output')!.textContent).toBe('5 格');
  });
});
