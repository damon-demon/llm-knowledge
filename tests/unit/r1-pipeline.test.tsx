import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import R1Stepper, { R1Figure, R1_STEPS } from '../../src/components/viz/R1Stepper';
import { boxLeft, boxRight, chipX, R1, R1_EDGES, R1_MODELS, R1_SIGNALS, R1_STAGES, R1_STEP_COUNT, rowY, signalsAt, stateAt } from '../../src/lib/r1-pipeline';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const edge = (id: string) => R1_EDGES.find((e) => e.id === id)!;

describe('r1-pipeline data', () => {
  it('six steps: R1-Zero, the four stages of R1, then distillation', () => {
    expect(R1_STAGES.map((s) => s.id)).toEqual(['zero', 'cold', 'rl', 'rs', 'all', 'distill']);
    expect(R1_STEP_COUNT).toBe(6);
    expect(R1_STEPS).toHaveLength(6);
  });
  it('only rules for R1-Zero; language consistency joins in the reasoning RL; the last RL stage adds a reward model', () => {
    expect([...signalsAt(0)]).toEqual(['acc', 'format']);
    expect(signalsAt(1).size).toBe(0);
    expect([...signalsAt(2)]).toEqual(['acc', 'lang']);
    expect([...signalsAt(4)]).toEqual(['acc', 'format', 'lang', 'rm']);
    expect(signalsAt(5).size).toBe(0);
    expect(() => signalsAt(6)).toThrow();
    // 代码里有对应函数的三种信号才带联动 key
    expect(R1_SIGNALS.filter((s) => s.hl).map((s) => s.hl)).toEqual(['acc', 'format', 'lang']);
  });
  it('step 4 starts again from the base model; the reasoning RL checkpoint only passes data, and so does step 4 to distillation', () => {
    expect(R1_STAGES[3].from).toBe('DeepSeek-V3-Base（重新训）');
    expect(edge('base-rs')).toMatchObject({ data: false, step: 3 });
    expect(edge('rl-rs')).toMatchObject({ data: true, step: 3 });
    expect(edge('rs-distill')).toMatchObject({ data: true, step: 5 });
    expect(R1_EDGES.filter((e) => e.data).map((e) => e.id)).toEqual(['rl-rs', 'rs-distill']);
  });
  it('states: done before the current step, now at it, todo after it', () => {
    expect([stateAt(1, 3), stateAt(3, 3), stateAt(4, 3)]).toEqual(['done', 'now', 'todo']);
  });
  it('boxes, the rail and the chips fit in the board without overlapping', () => {
    expect(boxLeft(0)).toBeGreaterThanOrEqual(0);
    expect(boxRight(0)).toBeLessThan(boxLeft(1));
    expect(boxRight(1)).toBeLessThan(R1.RAIL_X);
    expect(R1.RAIL_X).toBeLessThan(R1.W);
    const rows = [...R1_STAGES, ...R1_MODELS].map((b) => `${b.col}:${b.row}`);
    expect(new Set(rows).size).toBe(rows.length);
    expect(rowY(5) + R1.BOX_H).toBeLessThan(R1.CHIP_Y);
    expect(chipX(3) + R1.CHIP_W).toBeLessThanOrEqual(R1.W);
    expect(R1.CHIP_Y + R1.CHIP_H).toBeLessThanOrEqual(R1.H);
    // 每条箭头的尖落在一个方框的上边或右边
    for (const e of R1_EDGES) {
      const [x, y] = e.points[e.points.length - 1];
      const hit = [...R1_STAGES, ...R1_MODELS].some((b) => (y === rowY(b.row) && x > boxLeft(b.col) && x < boxRight(b.col)) || (x === boxRight(b.col) && y > rowY(b.row) && y < rowY(b.row) + R1.BOX_H));
      expect(hit, e.id).toBe(true);
    }
  });
});

describe('R1Figure', () => {
  it('step 1: R1-Zero and its box are the accent; the R1 stages are still dashed; two signals are on', () => {
    const html = renderToStaticMarkup(<R1Figure step={0} />);
    expect(count(html, /viz-tone-accent r1__stage r1__stage--now/g)).toBe(1);
    expect(count(html, /r1__stage--todo/g)).toBe(5);
    expect(html).toContain('class="viz-block viz-tone-accent r1__model r1__model--now"');
    expect(count(html, /r1__chip r1__chip--on/g)).toBe(2);
    expect(html).toContain('<g class="viz-block viz-tone-accent r1__chip r1__chip--on" data-hl="acc">');
    expect(html).toContain('<g class="viz-block viz-tone-accent r1__chip r1__chip--on" data-hl="format">');
    expect(html).toContain('<g class="viz-block viz-tone-muted r1__chip" data-hl="lang">');
    expect(count(html, /r1__edge r1__edge--now/g)).toBe(2);
    expect(html).toContain('<b data-v="reward">答案对错 + 格式，都是规则</b>');
    expect(html).not.toContain('<!-- -->');
  });
  it('step 4: the rail from the base model and the dashed data arrow are the accent', () => {
    const html = renderToStaticMarkup(<R1Figure step={3} />);
    expect(html).toContain('<g class="r1__edge r1__edge--now" data-edge="base-rs">');
    expect(html).toContain('<g class="r1__edge r1__edge--now r1__edge--data" data-edge="rl-rs">');
    expect(html).toContain('<b data-v="from">DeepSeek-V3-Base（重新训）</b>');
    expect(count(html, /r1__stage--done/g)).toBe(3);
  });
  it('step 6: distillation gets the data of step 4, and every other step is done', () => {
    const html = renderToStaticMarkup(<R1Figure step={5} />);
    expect(html).toContain('<g class="r1__edge r1__edge--now r1__edge--data" data-edge="rs-distill">');
    expect(count(html, /r1__stage--done/g)).toBe(5);
    expect(count(html, /r1__edge--todo/g)).toBe(0);
    expect(count(html, /r1__chip--on/g)).toBe(0);
    expect(count(renderToStaticMarkup(<R1Figure step={4} />), /r1__chip r1__chip--on/g)).toBe(4);
    expect(() => renderToStaticMarkup(<R1Figure step={6} />)).toThrow();
  });
});

describe('R1Stepper', () => {
  it('starts at step 1 of 6 with the first title', () => {
    const html = renderToStaticMarkup(<R1Stepper />);
    expect(html).toContain('1 / 6');
    expect(html).toContain(R1_STEPS[0].title);
    expect(html).toContain('data-step="0"');
  });
});
