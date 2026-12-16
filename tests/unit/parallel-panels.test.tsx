import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ParallelPanel from '../../src/components/viz/ParallelPanel';
import { criticalPath, fjMask, fjPositions, fjSegments, MASK_SIZE, PAR, PAR_SPAN, parH, parY, POS_Y, synthRow, totalSteps, VOTE_ROW, voteWinner } from '../../src/lib/parallel-panels';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('parallel-panels data', () => {
  it('fork–join: branches see the prefix and themselves, never each other; the join sees everything before it; nothing sees the future', () => {
    expect(fjSegments()).toEqual([-1, -1, 0, 0, 0, 1, 1, 2, 2]);
    const m = fjMask();
    const seg = fjSegments();
    for (let i = 0; i < 9; i++)
      for (let j = 0; j < 9; j++) {
        if (j > i) expect(m[i][j]).toBe(false);
        else if (seg[i] === 2 || seg[j] === -1 || seg[i] === seg[j]) expect(m[i][j]).toBe(true);
        else expect(m[i][j]).toBe(false);
      }
    // 分支 B 的两行看不见分支 A 的三列：这 6 格是 fork–join 比普通因果 mask 多挡掉的
    let extra = 0;
    for (let i = 0; i < 9; i++) for (let j = 0; j <= i; j++) if (!m[i][j]) extra++;
    expect(extra).toBe(6);
    // 只有一个分支时就是普通的因果 mask
    const one = fjMask(2, [3], 2);
    one.forEach((row, i) => row.forEach((v, j) => expect(v).toBe(j <= i)));
  });
  it('fork–join positions: both branches start right after the prefix, the join continues from the longest branch', () => {
    expect(fjPositions()).toEqual([0, 1, 2, 3, 4, 2, 3, 5, 6]);
    expect(fjPositions(1, [2, 4], 1)).toEqual([0, 1, 2, 1, 2, 3, 4, 5]);
  });
  it('critical path and total steps: vote 6 of 15, fork–join 7 of 9, two rounds 8 of 20; the vote picks A with 2 votes', () => {
    expect([criticalPath('vote'), totalSteps('vote')]).toEqual([6, 15]);
    expect([criticalPath('forkjoin'), totalSteps('forkjoin')]).toEqual([7, 9]);
    expect([criticalPath('rounds'), totalSteps('rounds')]).toEqual([8, 20]);
    expect(voteWinner()).toEqual({ answer: 'A', votes: 2 });
    expect(voteWinner(['C', 'D', 'D'])).toEqual({ answer: 'D', votes: 2 });
    expect(voteWinner(['A', 'B'])).toEqual({ answer: 'A', votes: 1 });
    // fork–join 的关键路径就是最后一个位置编号 + 1
    expect(Math.max(...fjPositions()) + 1).toBe(criticalPath('forkjoin'));
  });
  it('the chains, the mask and the position row fit in their boards', () => {
    expect(PAR.X0 + PAR_SPAN + PAR.X0).toBe(PAR.W);
    expect(parY(VOTE_ROW) + PAR.NODE_H + 2).toBeLessThanOrEqual(parH('vote'));
    expect(parY(synthRow(1)) + PAR.NODE_H + 2).toBeLessThanOrEqual(parH('rounds'));
    expect(PAR.MX + MASK_SIZE).toBeLessThanOrEqual(PAR.W - 20);
    expect(POS_Y + 6).toBeLessThanOrEqual(parH('forkjoin'));
  });
});

describe('ParallelPanel', () => {
  it('vote: three chains of 4, 6 and 5 steps, answers A B A, one vote box; the longest chain is the critical path', () => {
    const out = renderToStaticMarkup(<ParallelPanel kind="vote" />);
    expect(out).toContain('<div class="par" data-par="vote">');
    expect(count(out, /class="viz-block viz-tone-muted par__step"/g)).toBe(15);
    expect(count(out, /class="viz-block viz-tone-muted par__step" data-hl="path"/g)).toBe(6);
    expect(count(out, /class="par__ans par__ans--win"/g)).toBe(2);
    expect(count(out, /class="par__ans"/g)).toBe(1);
    expect(out).toContain('<g class="viz-block viz-tone-accent par__agg" data-hl="join">');
    expect(out).toContain('>投票 → A</text>');
    expect(out).toContain('<p class="par__row" data-hl="path">关键路径 <b data-v="path">6</b> 步，共 <b data-v="total">15</b> 步</p>');
    expect(out).toContain('<p class="par__row" data-hl="join">聚合：<b data-v="join">投票，A 得 2 票</b></p>');
    expect(out).not.toContain('viz-heat');
    expect(out).not.toContain('<!-- -->');
  });
  it('fork–join: a 9 × 9 mask whose join rows carry the join key, a cut outline around the B-rows × A-columns block, and the position row', () => {
    const out = renderToStaticMarkup(<ParallelPanel kind="forkjoin" />);
    expect(count(out, /class="viz-heat__cell"/g) + count(out, /class="viz-heat__cell viz-heat__cell--masked"/g)).toBe(81);
    // 下三角（含对角线）45 格，减去分支 B 看不见分支 A 的 6 格；汇总的两行看得见 8 + 9 格
    expect(count(out, /class="viz-heat__cell" data-i/g)).toBe(39);
    expect(count(out, /class="viz-heat__cell" data-i="\d" data-j="\d" data-w="0.75" [^>]*data-hl="join"/g)).toBe(17);
    expect(count(out, /<rect class="par__cut" data-hl="cut"/g)).toBe(1);
    expect(out).toContain('<rect class="par__cut" data-hl="cut" x="46.5" y="65.5" width="35" height="24"');
    expect(out).toMatch(/<g class="par__pos" data-hl="path"><text class="par__poslabel"[^>]*>位置<\/text>(<text class="par__posnum"[^>]*>\d<\/text>){9}<\/g>/);
    const nums = [...out.matchAll(/class="par__posnum"[^>]*>(\d)</g)].map((m) => Number(m[1]));
    expect(nums).toEqual([0, 1, 2, 3, 4, 2, 3, 5, 6]);
    expect(out).toContain('<b data-v="path">7</b> 步，共 <b data-v="total">9</b> 步');
    expect(out).toContain('<b data-v="join">汇总读全部分支</b>');
    expect(out).not.toContain('par__agg');
    expect(out).not.toContain('<!-- -->');
  });
  it('rounds: two rounds of three 3-step candidates, each closed by a synthesis box', () => {
    const out = renderToStaticMarkup(<ParallelPanel kind="rounds" />);
    expect(count(out, /class="viz-block viz-tone-muted par__step"/g)).toBe(18);
    expect(count(out, /class="viz-block viz-tone-muted par__step" data-hl="path"/g)).toBe(6);
    expect(count(out, /<g class="viz-block viz-tone-accent par__agg" data-hl="join">/g)).toBe(2);
    expect(out).toContain('>汇总</text>');
    expect(out).toContain('>汇总 → 答案</text>');
    expect(out).toContain('<b data-v="path">8</b> 步，共 <b data-v="total">20</b> 步');
    expect(out).toContain('<b data-v="join">每轮汇总全部候选</b>');
    expect(out).not.toContain('par__cut');
    expect(out).not.toContain('<!-- -->');
  });
});
