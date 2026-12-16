/**
 * r1-style-rl「图示」：DeepSeek-R1（2501.12948 v1 §2）从底座到 R1-Zero、R1 和蒸馏小模型的六步。
 * 右列是底座和 R1 的四个阶段，左列是 R1-Zero 和蒸馏。实线箭头是「接着训这个模型」，虚线箭头是「只传数据」：
 * 第 ③ 步的模型只用来拒绝采样，第 ④ 步从底座重新训（右边那条实线）。
 * 每一步写出起点、数据、奖励和得到的模型；最下面一排是这一步用到的信号。数字照论文 v1。
 */

/** 信号：规则判的答案对错、格式、语言一致性，以及模型打分（reward model，或请 DeepSeek-V3 判） */
export type R1Signal = 'acc' | 'format' | 'lang' | 'rm';

export const R1_SIGNALS: { key: R1Signal; label: string; hl?: string }[] = [
  { key: 'acc', label: '答案对错', hl: 'acc' },
  { key: 'format', label: '格式', hl: 'format' },
  { key: 'lang', label: '语言一致性', hl: 'lang' },
  { key: 'rm', label: '模型打分' },
];

export interface R1Stage {
  id: 'zero' | 'cold' | 'rl' | 'rs' | 'all' | 'distill';
  /** 方框里的字 */
  label: string;
  col: 0 | 1;
  row: number;
  from: string;
  data: string;
  reward: string;
  out: string;
  signals: R1Signal[];
}

/** 六步，顺序就是 Stepper 的顺序 */
export const R1_STAGES: R1Stage[] = [
  { id: 'zero', label: '① GRPO + 规则奖励', col: 0, row: 1, from: 'DeepSeek-V3-Base', data: '能用规则判对错的推理题（数学、代码）', reward: '答案对错 + 格式，都是规则', out: 'DeepSeek-R1-Zero', signals: ['acc', 'format'] },
  { id: 'cold', label: '② 冷启动 SFT', col: 1, row: 1, from: 'DeepSeek-V3-Base', data: '几千条可读的长 CoT', reward: '无（SFT）', out: '推理 RL 的起点', signals: [] },
  { id: 'rl', label: '③ 推理 RL', col: 1, row: 2, from: '第 ② 步的模型', data: '推理题', reward: '答案对错 + 语言一致性，直接相加', out: '用来采样的检查点', signals: ['acc', 'lang'] },
  { id: 'rs', label: '④ 拒绝采样 + SFT', col: 1, row: 3, from: 'DeepSeek-V3-Base（重新训）', data: '约 60 万条推理（只留对的）+ 约 20 万条非推理', reward: '不做 RL；按答案对错筛，一部分请 V3 判', out: 'SFT 后的模型', signals: ['acc', 'rm'] },
  { id: 'all', label: '⑤ 全场景 RL', col: 1, row: 4, from: '第 ④ 步的模型', data: '推理题 + 通用提示', reward: '推理题用规则，通用数据用 reward model；按 v2 的公式，四种信号都用到', out: 'DeepSeek-R1', signals: ['acc', 'format', 'lang', 'rm'] },
  { id: 'distill', label: '⑥ 蒸馏 SFT', col: 0, row: 4, from: '6 个 Qwen、Llama 模型', data: '第 ④ 步的约 80 万条', reward: '无（只做 SFT，没有 RL）', out: 'R1-Distill 系列', signals: [] },
];

export const R1_STEP_COUNT = R1_STAGES.length;

/** 方框以外的模型：底座和三个产物；step 是它在第几步被训出来（底座是 -1，一直都在） */
export interface R1Model {
  id: 'base' | 'r1zero' | 'r1' | 'small';
  label: string;
  col: 0 | 1;
  row: number;
  step: number;
}

export const R1_MODELS: R1Model[] = [
  { id: 'base', label: 'DeepSeek-V3-Base', col: 1, row: 0, step: -1 },
  { id: 'r1zero', label: 'R1-Zero', col: 0, row: 2, step: 0 },
  { id: 'r1', label: 'DeepSeek-R1', col: 1, row: 5, step: 4 },
  { id: 'small', label: 'Qwen、Llama 小模型', col: 0, row: 5, step: 5 },
];

/** 几何（SVG 坐标，y 向下）：两列方框，每行一个；右边的竖线是底座直连第 ④ 步的实线；最下面一排是信号 */
export const R1 = {
  W: 340,
  COL_X: [78, 250],
  BOX_W: [124, 132],
  BOX_H: 24,
  TOP: 6,
  PITCH: 36,
  RAIL_X: 330,
  CHIP_Y: 224,
  CHIP_W: 76,
  CHIP_H: 20,
  CHIP_GAP: 8,
  H: 250,
} as const;

export const rowY = (row: number): number => R1.TOP + row * R1.PITCH;
export const boxLeft = (col: 0 | 1): number => R1.COL_X[col] - R1.BOX_W[col] / 2;
export const boxRight = (col: 0 | 1): number => R1.COL_X[col] + R1.BOX_W[col] / 2;
export const chipX = (i: number): number => 6 + i * (R1.CHIP_W + R1.CHIP_GAP);

export interface R1Edge {
  id: string;
  /** 折线经过的点，最后一点是箭头尖 */
  points: [number, number][];
  /** true：只传数据（虚线）；false：接着训这个模型（实线） */
  data: boolean;
  /** 在第几步画成主色 */
  step: number;
}

const mid = (row: number) => rowY(row) + R1.BOX_H / 2;
const bottom = (row: number) => rowY(row) + R1.BOX_H;
const [L, R] = R1.COL_X;

export const R1_EDGES: R1Edge[] = [
  { id: 'base-zero', points: [[boxLeft(1), mid(0)], [L, mid(0)], [L, rowY(1)]], data: false, step: 0 },
  { id: 'zero-out', points: [[L, bottom(1)], [L, rowY(2)]], data: false, step: 0 },
  { id: 'base-cold', points: [[R, bottom(0)], [R, rowY(1)]], data: false, step: 1 },
  { id: 'cold-rl', points: [[R, bottom(1)], [R, rowY(2)]], data: false, step: 2 },
  { id: 'rl-rs', points: [[R, bottom(2)], [R, rowY(3)]], data: true, step: 3 },
  { id: 'base-rs', points: [[boxRight(1), mid(0)], [R1.RAIL_X, mid(0)], [R1.RAIL_X, mid(3)], [boxRight(1), mid(3)]], data: false, step: 3 },
  { id: 'rs-all', points: [[R, bottom(3)], [R, rowY(4)]], data: false, step: 4 },
  { id: 'all-out', points: [[R, bottom(4)], [R, rowY(5)]], data: false, step: 4 },
  { id: 'rs-distill', points: [[boxLeft(1), mid(3)], [L, mid(3)], [L, rowY(4)]], data: true, step: 5 },
  { id: 'distill-out', points: [[L, bottom(4)], [L, rowY(5)]], data: false, step: 5 },
];

/** 方框、箭头在第 step 步的状态：之前做过的、正在做的、还没做的 */
export type R1State = 'done' | 'now' | 'todo';
export const stateAt = (at: number, step: number): R1State => (at < step ? 'done' : at === step ? 'now' : 'todo');

/** 第 step 步亮起的信号 */
export function signalsAt(step: number): Set<R1Signal> {
  if (step < 0 || step >= R1_STEP_COUNT) throw new Error(`step ${step} out of range`);
  return new Set(R1_STAGES[step].signals);
}
