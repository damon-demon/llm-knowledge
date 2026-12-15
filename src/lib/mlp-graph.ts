/**
 * 两层 MLP + softmax 交叉熵的计算图，给 mlp-backprop 页的分步图用：
 * x → z1 = xW1 + b1 → h = ReLU(z1) → z2 = hW2 + b2 → L = CE(softmax(z2), y)。
 * 每一步算出一个节点：前 4 步是 forward，后 5 步是 backward。节点 id 同时是联动高亮的 key。
 */
export type MlpNode = 'z1' | 'h' | 'z2' | 'loss' | 'dz2' | 'dw2' | 'dh' | 'dz1' | 'dw1';

/** 计算顺序：第 i 步算出 MLP_ORDER[i] */
export const MLP_ORDER: readonly MlpNode[] = ['z1', 'h', 'z2', 'loss', 'dz2', 'dw2', 'dh', 'dz1', 'dw1'];
export const MLP_STEP_COUNT = MLP_ORDER.length;
/** forward 的步数：step < MLP_FORWARD 是 forward，之后是 backward */
export const MLP_FORWARD = 4;

/** 节点在第 step 步时的状态：还没算 / 这一步正在算 / 已经算好 */
export type Phase = 'todo' | 'now' | 'done';

function checkStep(fn: string, step: number): void {
  if (!Number.isInteger(step) || step < 0 || step >= MLP_STEP_COUNT) {
    throw new Error(`${fn}: step must be an integer in [0, ${MLP_STEP_COUNT - 1}], got ${step}`);
  }
}

/** 第 step 步算出的节点 */
export function mlpCurrent(step: number): MlpNode {
  checkStep('mlpCurrent', step);
  return MLP_ORDER[step];
}

export function mlpPhase(node: MlpNode, step: number): Phase {
  checkStep('mlpPhase', step);
  const i = MLP_ORDER.indexOf(node);
  return i < step ? 'done' : i === step ? 'now' : 'todo';
}

/** 一条边：from 的值参与计算 to；边的状态跟着 to 走 */
export interface MlpEdge {
  from: MlpNode | 'x';
  to: MlpNode;
  /** 边上的运算 */
  op: string;
}

export const MLP_EDGES: readonly MlpEdge[] = [
  { from: 'x', to: 'z1', op: 'W₁' },
  { from: 'z1', to: 'h', op: 'ReLU' },
  { from: 'h', to: 'z2', op: 'W₂' },
  { from: 'z2', to: 'loss', op: 'CE' },
  { from: 'loss', to: 'dz2', op: 'p − Y' },
  { from: 'dz2', to: 'dw2', op: 'hᵀ·' },
  { from: 'dz2', to: 'dh', op: '·W₂ᵀ' },
  { from: 'dh', to: 'dz1', op: 'ReLU′' },
  { from: 'dz1', to: 'dw1', op: 'xᵀ·' },
];

/** backward 每一步要从 forward 的 cache 里读哪个值（图里给它描一圈主色边） */
export const MLP_USES: Readonly<Partial<Record<MlpNode, readonly (MlpNode | 'x')[]>>> = {
  dz2: ['z2'],
  dw2: ['h'],
  dz1: ['z1'],
  dw1: ['x'],
};

/** 每个节点在图里显示的名字 */
export const MLP_LABEL: Readonly<Record<MlpNode | 'x', string>> = {
  x: 'x',
  z1: 'z₁',
  h: 'h',
  z2: 'z₂',
  loss: 'L',
  dz2: 'dz₂',
  dw2: 'dW₂',
  dh: 'dh',
  dz1: 'dz₁',
  dw1: 'dW₁',
};

/** 每一步的公式（图下方显示，顺序和 MLP_ORDER 一致） */
export const MLP_EQ: Readonly<Record<MlpNode, string>> = {
  z1: 'z₁ = x·W₁ + b₁    (B, H)',
  h: 'h = ReLU(z₁)    (B, H)',
  z2: 'z₂ = h·W₂ + b₂    (B, C)',
  loss: 'L = −(1/B)·Σ log softmax(z₂)[y]',
  dz2: 'dz₂ = (softmax(z₂) − Y) / B    (B, C)',
  dw2: 'dW₂ = hᵀ·dz₂    db₂ = Σ dz₂',
  dh: 'dh = dz₂·W₂ᵀ    (B, H)',
  dz1: 'dz₁ = dh ⊙ 1[z₁ > 0]    (B, H)',
  dw1: 'dW₁ = xᵀ·dz₁    db₁ = Σ dz₁',
};

/**
 * 分步图的几何（SVG 坐标）：宽、高、节点宽高；三行的顶边 y（forward 值、反传的梯度、参数梯度）；公式的基线 y；
 * 每个节点的中心 x 和所在的行。
 */
export const MG = { W: 340, H: 158, NW: 40, NH: 22, ROWS: [14, 66, 112], EQ: 152 } as const;

export const MLP_POS: Readonly<Record<MlpNode | 'x', { x: number; row: 0 | 1 | 2 }>> = {
  x: { x: 24, row: 0 },
  z1: { x: 96, row: 0 },
  h: { x: 170, row: 0 },
  z2: { x: 244, row: 0 },
  loss: { x: 316, row: 0 },
  dz2: { x: 244, row: 1 },
  dh: { x: 170, row: 1 },
  dz1: { x: 96, row: 1 },
  dw2: { x: 207, row: 2 },
  dw1: { x: 59, row: 2 },
};

/**
 * 边的起止点：同一行从 from 的侧边连到 to 的侧边；跨行从 from 的底边中点连到 to 的顶边
 * （loss → dz2 从 L 的底边连到 dz₂ 的右边）。
 */
export function edgeEnds(e: MlpEdge): { x1: number; y1: number; x2: number; y2: number } {
  const a = MLP_POS[e.from];
  const b = MLP_POS[e.to];
  const top = (row: number) => MG.ROWS[row];
  const mid = (row: number) => MG.ROWS[row] + MG.NH / 2;
  const half = MG.NW / 2;
  if (a.row === b.row) {
    const dir = b.x > a.x ? 1 : -1;
    return { x1: a.x + dir * half, y1: mid(a.row), x2: b.x - dir * half, y2: mid(b.row) };
  }
  if (e.from === 'loss') return { x1: a.x, y1: top(a.row) + MG.NH, x2: b.x + half, y2: mid(b.row) };
  return { x1: a.x, y1: top(a.row) + MG.NH, x2: b.x, y2: top(b.row) };
}
