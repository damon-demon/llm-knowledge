import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { MaxEntPlot } from '../../src/components/viz/MaxEntExplorer';
import { ME_BETAS, ME_INIT, ME_LEAF, ME_R, ME_REF, ME_SEQS, MEX, meFmt, meGibbs, meKl, meOne, meSoftValue, meTree } from '../../src/lib/maxent-rl';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const objective = (p: number[], beta: number) => p.reduce((s, x, a) => s + x * ME_R[a], 0) - beta * meKl(p, ME_REF);

describe('one step: the KL-regularised optimum', () => {
  it('is π_ref·e^{r/β} normalised, and at β = 0.2 it moves mass from y₄ and y₅ to y₁, y₂ and y₃', () => {
    expect(ME_BETAS[ME_INIT]).toBe(0.2);
    const pi = meGibbs(ME_R, ME_REF, 0.2);
    const w = ME_R.map((r, a) => ME_REF[a] * Math.exp(r / 0.2));
    const z = w.reduce((s, x) => s + x, 0);
    pi.forEach((p, a) => expect(p).toBeCloseTo(w[a] / z, 12));
    expect(pi.reduce((s, p) => s + p, 0)).toBeCloseTo(1, 12);
    expect(pi.map((p) => +p.toFixed(3))).toEqual([0.193, 0.284, 0.392, 0.117, 0.013]);
  });

  it('beats every other distribution on E[r] − β·KL, and its value is the soft value β log Z', () => {
    for (const beta of ME_BETAS) {
      const one = meOne(beta);
      expect(one.v, String(beta)).toBeCloseTo(one.er - beta * one.kl, 10);
      // 往 π* 里掺一点别的分布（每个动作的独热和 π_ref），目标都变小
      for (let a = 0; a < 6; a++) {
        const q = a < 5 ? ME_R.map((_, b) => (b === a ? 1 : 0)) : ME_REF;
        const mix = one.pi.map((p, b) => 0.9 * p + 0.1 * q[b]);
        expect(objective(mix, beta), `${beta} ${a}`).toBeLessThan(objective(one.pi, beta) + 1e-12);
      }
    }
  });

  it('goes to the best answer as β → 0 and back to π_ref as β → ∞; the soft value goes from max r + β log π_ref(y₁) to E_π_ref[r]', () => {
    const small = meOne(0.01);
    expect(small.pi[0]).toBeGreaterThan(0.9999);
    expect(small.v).toBeCloseTo(1 + 0.01 * Math.log(0.02), 6);
    const big = meOne(100);
    big.pi.forEach((p, a) => expect(Math.abs(p - ME_REF[a])).toBeLessThan(0.002));
    expect(big.v).toBeCloseTo(0.384, 3);
    expect(big.kl).toBeLessThan(1e-4);
    // 中间：期望 reward 和 KL 都随 β 变小而单调变大
    for (let i = 1; i < ME_BETAS.length; i++) {
      expect(meOne(ME_BETAS[i]).er).toBeLessThan(meOne(ME_BETAS[i - 1]).er);
      expect(meOne(ME_BETAS[i]).kl).toBeLessThan(meOne(ME_BETAS[i - 1]).kl);
    }
  });

  it('with a uniform reference, KL(π‖U) = log 5 − H(π), so the KL-regularised and the entropy-regularised optima are the same', () => {
    const u = [0.2, 0.2, 0.2, 0.2, 0.2];
    const pi = meGibbs(ME_R, u, 0.5);
    const h = -pi.reduce((s, p) => s + p * Math.log(p), 0);
    expect(meKl(pi, u)).toBeCloseTo(Math.log(5) - h, 12);
    // 熵正则 max E[r] + αH 的最大值是 α log Σ e^{r/α}，比 KL 正则的 soft 价值多 β log 5
    expect(meSoftValue(ME_R, u, 0.5) + 0.5 * Math.log(5)).toBeCloseTo(0.5 * Math.log(ME_R.reduce((s, r) => s + Math.exp(r / 0.5), 0)), 12);
  });

  it('does not overflow for small β', () => {
    expect(meSoftValue([1000, 0], [0.5, 0.5], 0.01)).toBeCloseTo(1000 + 0.01 * Math.log(0.5), 8);
    expect(meSoftValue([1, 0], [0, 1], 1e-3)).toBe(0);
    expect(meGibbs([1000, 0], [0.5, 0.5], 0.01)[0]).toBe(1);
  });
});

describe('two steps: soft Bellman on the tree', () => {
  it('backs up β log(½e^{V/β} + ½e^{V/β}) from the leaves, and tends to the max as β → 0', () => {
    const t = meTree(1);
    expect(t.v.a).toBeCloseTo(Math.log(0.5 * Math.exp(0.8) + 0.5 * Math.exp(0.7)), 12);
    expect(t.v.b).toBeCloseTo(Math.log(0.5 * Math.exp(1) + 0.5), 12);
    expect(t.v.s0).toBeCloseTo(Math.log(0.5 * Math.exp(t.v.a) + 0.5 * Math.exp(t.v.b)), 12);
    const z = meTree(0.01);
    expect(z.v.s0).toBeCloseTo(1 + 0.01 * Math.log(0.25), 6);
    expect(z.seq.ba).toBeGreaterThan(0.9999);
    const far = meTree(100);
    expect(far.v.s0).toBeCloseTo((0.8 + 0.7 + 1 + 0) / 4, 2);
  });

  it('prefers the risky branch b for small β and the safe branch a once β ≥ 0.5', () => {
    expect(meTree(0.2).pi.s0[0]).toBeCloseTo(0.37, 2);
    for (const beta of ME_BETAS) expect(meTree(beta).v.a > meTree(beta).v.b, String(beta)).toBe(beta >= 0.5);
    expect(meTree(1).pi.s0[0]).toBeCloseTo(0.533, 3);
  });

  it('multiplies the token policies into the closed form over whole answers: π_ref(y)·e^{R(y)/β}/Z with π_ref(y) = 1/4', () => {
    for (const beta of ME_BETAS) {
      const t = meTree(beta);
      const direct = meGibbs(
        ME_SEQS.map((y) => ME_LEAF[y]),
        [0.25, 0.25, 0.25, 0.25],
        beta,
      );
      ME_SEQS.forEach((y, i) => expect(t.seq[y], `${beta} ${y}`).toBeCloseTo(direct[i], 12));
      expect(t.v.s0, String(beta)).toBeCloseTo(meSoftValue(ME_SEQS.map((y) => ME_LEAF[y]), [0.25, 0.25, 0.25, 0.25], beta), 12);
    }
  });
});

describe('the plot', () => {
  it('reads out one step at β = 0.2: the identity β log Z = E[r] − β·KL holds', () => {
    const html = renderToStaticMarkup(<MaxEntPlot beta={0.2} tree={false} />);
    expect(read(html, 'er')).toBe('0.691');
    expect(read(html, 'kl')).toBe('0.725');
    expect(read(html, 'h')).toBe('1.350');
    expect(read(html, 'v')).toBe('0.546');
    expect(read(html, 'ident')).toBe('0.546');
    expect(html).toContain('（π_ref 下是 0.384）');
    expect(html).toContain('（π_ref 的熵是 1.330）');
    expect(html).toContain('0.691 − 0.2 × 0.725 = ');
    expect(html).toContain('data-beta="0.2" data-tree="0"');
    expect(read(renderToStaticMarkup(<MaxEntPlot beta={0.01} tree={false} />), 'er')).toBe('1.000');
    expect(read(renderToStaticMarkup(<MaxEntPlot beta={100} tree={false} />), 'kl')).toBe('0.000');
    expect(html).not.toContain('<!-- -->');
  });

  it('reads out the tree at β = 0.2 and at β = 1', () => {
    const a = renderToStaticMarkup(<MaxEntPlot beta={0.2} tree />);
    expect(read(a, 'va')).toBe('0.756');
    expect(read(a, 'vb')).toBe('0.863');
    expect(read(a, 'v0')).toBe('0.816');
    expect(read(a, 'pa')).toBe('0.370');
    expect(a).toContain('（V(s_b) 更大）');
    expect(read(a, 'seq')).toBe('0.23、0.14、0.63、0.00');
    expect(read(a, 'ter')).toBe('0.908');
    expect(a).toContain('（不加正则时 0.8、1、1）');
    const b = renderToStaticMarkup(<MaxEntPlot beta={1} tree />);
    expect(read(b, 'pa')).toBe('0.533');
    expect(b).toContain('（V(s_a) 更大）');
    expect(b).toContain('data-beta="1" data-tree="1"');
    expect(a).not.toContain('<!-- -->');
    expect(b).not.toContain('<!-- -->');
  });

  it('draws π_ref hollow and π* solid in every group, and keeps every bar and label inside the board', () => {
    const html = renderToStaticMarkup(<MaxEntPlot beta={0.2} tree={false} />);
    expect(count(html, /class="mex__ref"/g)).toBe(5);
    expect(count(html, /class="mex__pi"/g)).toBe(5);
    // 哪组柱是哪个：空心柱画 π_ref，主色柱画 π*，柱上的数是 π*
    const pi = meOne(0.2).pi;
    const bh = (p: number) => p * MEX.BAR_H;
    for (let a = 0; a < 5; a++) {
      const x = MEX.GROUP_X[a];
      expect(html).toContain(`<rect class="mex__ref" x="${x - MEX.BAR_W - 1}" y="${MEX.BAR_Y0 - bh(ME_REF[a])}" width="${MEX.BAR_W}" height="${bh(ME_REF[a])}"></rect>`);
      expect(html).toContain(`<rect class="mex__pi" x="${x + 1}" y="${MEX.BAR_Y0 - bh(pi[a])}" width="${MEX.BAR_W}" height="${bh(pi[a])}"></rect>`);
    }
    expect(html).toContain(`<g class="mex__gibbs" data-hl="gibbs"><rect class="mex__pi"`);
    for (const p of ['0.19', '0.28', '0.39', '0.12', '0.01']) expect(html).toContain(`>${p}</text>`);
    expect(MEX.BAR_Y0 - MEX.BAR_H - 12).toBeGreaterThan(12);
    expect(MEX.BAR_Y0 + 24).toBeLessThanOrEqual(MEX.H - 4);
    expect(MEX.GROUP_X[0] - MEX.BAR_W - 1).toBeGreaterThan(20);
    expect(MEX.GROUP_X[4] + 1 + MEX.BAR_W).toBeLessThan(MEX.W - 20);
  });

  it('writes the soft value in every node of the tree, the max next to it, π* on the edges and the probability of every answer at the leaves', () => {
    const html = renderToStaticMarkup(<MaxEntPlot beta={0.2} tree />);
    const t = meTree(0.2);
    expect(count(html, /class="mex__node"/g)).toBe(3);
    expect(count(html, /class="mex__edge"/g)).toBe(6);
    // 哪个节点写哪个值：根、s_a、s_b 各写自己的 soft 价值和不加正则时的 max
    const node = (x: number, y: number, v: number, hard: number) =>
      `<circle class="mex__node" cx="${x}" cy="${y}" r="${MEX.NODE_R}"></circle><text class="mex__v" x="${x}" y="${y + 3}" text-anchor="middle">${meFmt(v)}</text><text class="mex__hard" x="${x + MEX.NODE_R + 3}" y="${y + 3}">max ${hard}</text>`;
    expect(html).toContain(node(MEX.ROOT[0], MEX.ROOT[1], t.v.s0, 1));
    expect(html).toContain(node(MEX.MID[0][0], MEX.MID[0][1], t.v.a, 0.8));
    expect(html).toContain(node(MEX.MID[1][0], MEX.MID[1][1], t.v.b, 1));
    expect(html).toContain('<g class="mex__first" data-hl="first"><text class="mex__elabel"');
    expect(html).toContain('>a 0.37</text>');
    expect(html).toContain('>b 0.63</text>');
    expect([...html.matchAll(/class="mex__elabel"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['a 0.37', 'b 0.63', 'a 0.62', 'b 0.38', 'a 0.99', 'b 0.01']);
    for (const [y, p] of [
      ['aa', '0.23'],
      ['ab', '0.14'],
      ['ba', '0.63'],
      ['bb', '0.00'],
    ]) {
      const i = ME_SEQS.indexOf(y as (typeof ME_SEQS)[number]);
      expect(html).toContain(`<text class="mex__tick" x="${MEX.LEAF_X[i]}" y="${MEX.LEAF_Y}" text-anchor="middle">${y}，R = ${ME_LEAF[y as (typeof ME_SEQS)[number]]}</text><text class="mex__prob" x="${MEX.LEAF_X[i]}" y="${MEX.LEAF_Y + 12}" text-anchor="middle">p = ${p}</text>`);
    }
    expect(MEX.LEAF_Y + 12).toBeLessThanOrEqual(MEX.H - 4);
  });

  it('links the bars, the tree and the readouts by key', () => {
    const one = renderToStaticMarkup(<MaxEntPlot beta={0.2} tree={false} />);
    for (const k of ['gibbs', 'er', 'kl', 'soft']) expect(count(one, new RegExp(`data-hl="${k}"`, 'g')), k).toBe(1);
    const two = renderToStaticMarkup(<MaxEntPlot beta={0.2} tree />);
    for (const k of ['backup', 'first', 'seq']) expect(count(two, new RegExp(`data-hl="${k}"`, 'g')), k).toBe(2);
    expect(two).not.toContain('data-hl="gibbs"');
    expect(meFmt(-0.0004)).toBe('0.000');
    expect(meFmt(1.5, 1)).toBe('1.5');
  });
});
