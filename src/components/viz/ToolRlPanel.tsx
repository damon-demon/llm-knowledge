import { TR_ROLLOUTS, trCounts, trIsCall, trReward, trTokens, type TrKind } from '../../lib/tool-use-rl';

interface Props {
  kind: TrKind;
}

/**
 * tool-use-rl 页 Compare 面板（静态，纯 HTML）：Search-R1、ReTool、ZeroSearch 各一条示意的 rollout。
 * 每行是一段文本：左边是谁写的（策略，或检索器、解释器、模拟器），中间是文本，右边是这段的 token 数和掩码。
 * 策略写的行是主色的实线框、「进 loss」；工具返回的行是虚线框、「掩掉」。最下面是奖励和进 loss、掩掉的 token 数。
 * 联动 key：call（带工具调用的那几段 ↔ 维度表「工具」一列 ↔ tool_use_rl.py 里解析工具调用的一行）、
 * env（工具返回那几行的「谁写的」↔「环境」一列 ↔ rollout 里调检索器的一行）、
 * mask（工具返回那几行的「掩掉」↔「掩码」一列 ↔ 构造 loss mask 的一行）、
 * reward（奖励那一行 ↔「奖励」一列 ↔ 算精确匹配的一行）。
 */
export default function ToolRlPanel({ kind }: Props) {
  const r = TR_ROLLOUTS[kind];
  const c = trCounts(kind);
  const reward = trReward(kind);
  return (
    <div className="trp" data-trp={kind}>
      <p className="trp__task">{`${r.question}标准答案 ${r.gold}`}</p>
      <ul className="trp__rows">
        {r.segs.map((s, i) => {
          const n = trTokens(s.text).length;
          const tool = s.who === 'tool';
          return (
            <li key={i} className={`trp__row trp__row--${s.who}`} data-seg={i}>
              <span className="trp__who" data-hl={tool ? 'env' : undefined}>
                {tool ? r.tool : '策略'}
              </span>
              <span className="trp__text" data-hl={trIsCall(s) ? 'call' : undefined}>
                {s.text}
              </span>
              <span className={`trp__mask trp__mask--${tool ? 'off' : 'on'}`} data-hl={tool ? 'mask' : undefined}>
                {tool ? `${n} 个，掩掉` : `${n} 个，进 loss`}
              </span>
            </li>
          );
        })}
      </ul>
      <p className="trp__reward" data-hl="reward">
        {reward.text}
      </p>
      <p className="trp__count">
        {'进 loss '}
        <b data-v="policy">{String(c.policy)}</b>
        {' 个 token，掩掉 '}
        <b data-v="tool">{String(c.tool)}</b>
        {' 个'}
      </p>
    </div>
  );
}
