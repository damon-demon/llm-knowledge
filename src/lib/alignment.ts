/** 对齐算法里可能用到的四个模型 */
export type ModelRole = 'policy' | 'reference' | 'reward' | 'value';
export const MODEL_ROLES: readonly ModelRole[] = ['policy', 'reference', 'reward', 'value'];

/** 训练中要更新 / 只做推理 / 不需要 */
export type ModelUse = 'train' | 'frozen' | 'none';

export type AlignMethod = 'ppo' | 'grpo' | 'dpo';

export interface MethodSpec {
  name: string;
  models: Record<ModelRole, ModelUse>;
  /** 右侧标签：不写时按 use 显示「训练」「冻结」「不需要」 */
  notes?: Partial<Record<ModelRole, string>>;
  /** 一轮训练循环的步骤 */
  loop: string[];
}

export const ROLE_LABEL: Readonly<Record<ModelRole, string>> = {
  policy: 'policy πθ',
  reference: 'reference πref',
  reward: 'reward model',
  value: 'value model',
};

export const USE_LABEL: Readonly<Record<ModelUse, string>> = { train: '训练', frozen: '冻结', none: '不需要' };

export const METHODS: Readonly<Record<AlignMethod, MethodSpec>> = {
  ppo: {
    name: 'PPO',
    models: { policy: 'train', reference: 'frozen', reward: 'frozen', value: 'train' },
    loop: ['在线采样', 'reward model 打分 + 逐\u00a0token\u00a0KL', 'GAE 算优势', 'clip 更新 π 和 V'],
  },
  grpo: {
    name: 'GRPO',
    models: { policy: 'train', reference: 'frozen', reward: 'frozen', value: 'none' },
    notes: { reward: '或用规则' },
    loop: ['每题采样 G 个', '打分', '组内标准化', 'clip 更新 π，KL 进 loss'],
  },
  dpo: {
    name: 'DPO',
    models: { policy: 'train', reference: 'frozen', reward: 'none', value: 'none' },
    notes: { reward: '隐式' },
    loop: ['离线偏好对', '算 4 个序列 log-prob', 'logistic loss'],
  },
};

/** 一共要几个模型、其中几个要训练 */
export function modelCount(m: MethodSpec): { total: number; trained: number } {
  const uses = MODEL_ROLES.map((r) => m.models[r]);
  return { total: uses.filter((u) => u !== 'none').length, trained: uses.filter((u) => u === 'train').length };
}

/** TrainLoop 面板的几何（SVG 坐标）：宽、行高、行距、上边距、方块宽、右侧标签的 x */
export const TL = { W: 200, ROW: 22, GAP: 6, TOP: 4, BOX: 122, TAG: 132 } as const;
export const TL_H = TL.TOP * 2 + MODEL_ROLES.length * TL.ROW + (MODEL_ROLES.length - 1) * TL.GAP;
