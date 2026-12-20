import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';
import {
  CT_EOT,
  CT_HEADER,
  CT_IGNORE,
  CT_LENGTHS,
  CT_MAX_LEN,
  CT_MESSAGES,
  CT_NAMES,
  CTX,
  ctBlockMask,
  ctCount,
  ctCross,
  ctDocs,
  ctLabelled,
  ctLabels,
  ctPack,
  ctPacked,
  ctPadded,
  ctPositions,
  ctRender,
  ctRoleCounts,
  ctRows,
  ctxX,
  ctxY,
  type CtRole,
  type CtToken,
} from '../../lib/chat-template';

const tokens = ctRender(CT_MESSAGES);
const rows = ctRows(tokens);
const labelled = ctLabelled(tokens);
const labels = ctLabels(tokens);
const nLab = labelled.filter(Boolean).length;
const roles = ctRoleCounts(tokens);
const msgs = { system: 0, user: 0, assistant: 0 } as Record<CtRole, number>;
for (const m of CT_MESSAGES) msgs[m.role] += 1;
const nHeader = tokens.filter((t) => t.part === 'header').length;
const nEot = tokens.filter((t) => t.part === 'eot').length;
const pack = ctPack(CT_LENGTHS, CT_MAX_LEN);
const row1 = pack[0].map((i) => CT_LENGTHS[i]);
const mask = ctBlockMask(row1);
const cross = ctCross(row1);
const pos = ctPositions(row1);
const padded = ctPadded(CT_LENGTHS, CT_MAX_LEN);
const packed = ctPacked(CT_LENGTHS, CT_MAX_LEN);
const pct = (a: number, b: number) => `${Math.round((100 * a) / b)}%`;
const ROLE_ZH: Record<CtRole, string> = { system: '系统', user: '用户', assistant: '助手' };

export const CT_STEPS: StepDef[] = [
  {
    title: '消息列表',
    caption: `训练样本先是一组消息，每条有角色和内容：${CT_MESSAGES.length} 条，system ${msgs.system} 条、user ${msgs.user} 条、assistant ${msgs.assistant} 条。`,
  },
  {
    title: '套上模板',
    caption: `模板在开头放一个 <bos>，每条消息前面加角色头、后面加 ${CT_EOT}，内容按空格切成 token，一共 ${tokens.length} 个。推理时模板在末尾再补一个 ${CT_HEADER.assistant}，模型从这里接着写；训练时不补。这个模板是示意的，真实模型的模板各不相同，训练和推理要用同一个。`,
  },
  {
    title: 'token 和角色',
    caption: `每个 token 记下它属于哪条消息的哪个角色：system ${roles.system} 个、user ${roles.user} 个、assistant ${roles.assistant} 个，<bos> 不属于任何一条消息。哪些位置算损失，就按这一列来定。`,
  },
  {
    title: '只给助手的回答标签',
    caption: `助手的内容和它的 ${CT_EOT} 拿自己当标签，其余 ${tokens.length - nLab} 个位置是 ${CT_IGNORE}，算交叉熵时跳过（PyTorch 的 ignore_index 默认就是 ${CT_IGNORE}）。助手的头不算，推理时它由模板补上；${CT_EOT} 要算，模型要学会在这里停。算损失时第 t 个位置的输出预测第 t + 1 个位置的标签。`,
  },
  {
    title: '打包、块对角掩码和位置重置',
    caption: `长度 ${CT_LENGTHS.join('、')} 的 ${CT_LENGTHS.length} 条样本各补到 ${CT_MAX_LEN} 是 ${padded.slots} 格，${padded.pad} 格是 padding；按顺序装进长 ${CT_MAX_LEN} 的行只要 ${packed.rows} 行。同一行里的样本不能互相看：第 1 行的掩码只留每条样本自己的下三角（${ctCount(mask)} 格），普通的因果掩码还会放进 ${ctCount(cross)} 格跨样本的（警示色虚线）。位置编号每条样本从 0 重新数；每条样本的第一个 token 也不当作上一条的预测目标。`,
  },
];

const partClass = (t: CtToken) => `ctx__tok ctx__tok--${t.part}`;
const roleClass = (t: CtToken) => (t.role === null ? '' : ` ctx__tok--${t.role}`);

function Names() {
  return (
    <g className="ctx__names">
      {CT_MESSAGES.map((m, r) => (
        <text key={r} className="ctx__name" x={CTX.NAME_X} y={ctxY(r) + 15} textAnchor="end">
          {ROLE_ZH[m.role]}
        </text>
      ))}
    </g>
  );
}

function Messages() {
  return (
    <g className="ctx__msgs">
      {CT_MESSAGES.map((m, r) => (
        <g key={r} className="ctx__msgbox">
          <rect className="ctx__msg" x={CTX.X0} y={ctxY(r)} width={4 * CTX.COL + CTX.CELL_W} height={CTX.CELL_H} />
          <text className="ctx__v" x={CTX.X0 + 8} y={ctxY(r) + 15}>
            {`{ role: "${m.role}", content: "${m.content}" }`}
          </text>
        </g>
      ))}
    </g>
  );
}

/** step 1、2、3：按消息分行的 token；withRole 给格子上角色的颜色，withLabel 把格子下面的编号换成标签的小框 */
function Tokens({ withRole, withLabel }: { withRole: boolean; withLabel: boolean }) {
  return (
    <g className="ctx__toks">
      {rows.map((cells, r) =>
        cells.map(({ token, index }, c) => {
          const x = ctxX(c);
          const y = ctxY(r);
          const hl = token.part === 'header' ? 'header' : token.part === 'eot' ? 'eot' : undefined;
          const on = withLabel && labelled[index];
          return (
            <g key={index}>
              <g className="ctx__cell" data-i={index} data-hl={hl}>
                <rect className={`${partClass(token)}${withRole ? roleClass(token) : ''}${on ? ' ctx__tok--lab' : ''}`} x={x} y={y} width={CTX.CELL_W} height={CTX.CELL_H} />
                <text className="ctx__v" x={x + CTX.CELL_W / 2} y={y + 15} textAnchor="middle">
                  {token.text}
                </text>
              </g>
              {withLabel ? (
                <g className="ctx__labg" data-i={index} data-hl={on ? 'label' : undefined}>
                  <rect className={on ? 'ctx__labbox ctx__labbox--on' : 'ctx__labbox'} x={x + 6} y={y + CTX.CELL_H + 3} width={CTX.CELL_W - 12} height={14} />
                  <text className={on ? 'ctx__lab ctx__lab--on' : 'ctx__lab'} x={x + CTX.CELL_W / 2} y={y + CTX.CELL_H + 13} textAnchor="middle">
                    {String(labels[index])}
                  </text>
                </g>
              ) : (
                <text className="ctx__idx" x={x + CTX.CELL_W / 2} y={y + CTX.CELL_H + 13} textAnchor="middle">
                  {String(index)}
                </text>
              )}
            </g>
          );
        }),
      )}
    </g>
  );
}

function Slots({ x, y, docs, pad }: { x: number; y: number; docs: number[]; pad: number }) {
  return (
    <>
      {docs.map((d, k) => (
        <g key={k}>
          <rect className={`ctx__slot ctx__slot--d${d % 2}`} x={x + k * CTX.SLOT} y={y} width={CTX.SLOT_IN} height={CTX.SLOT_IN} />
          <text className="ctx__s" x={x + k * CTX.SLOT + CTX.SLOT_IN / 2} y={y + 9} textAnchor="middle">
            {CT_NAMES[d]}
          </text>
        </g>
      ))}
      {pad > 0 && (
        <g className="ctx__pads" data-hl="pad">
          {Array.from({ length: pad }, (_, k) => (
            <rect key={k} className="ctx__slot ctx__slot--pad" x={x + (docs.length + k) * CTX.SLOT} y={y} width={CTX.SLOT_IN} height={CTX.SLOT_IN} />
          ))}
        </g>
      )}
    </>
  );
}

function Packing() {
  const docsOf = (idx: number[]) => idx.flatMap((i) => Array.from({ length: CT_LENGTHS[i] }, () => i));
  const rowDocs = ctDocs(row1).map((d) => pack[0][d]);
  const top = 30;
  const low = 126;
  return (
    <g className="ctx__pack">
      <text className="ctx__head" x={CTX.X0} y={top - 8}>
        {`各补到 ${CT_MAX_LEN}`}
      </text>
      {CT_LENGTHS.map((n, i) => (
        <g key={i} className="ctx__prow" data-row={i}>
          <text className="ctx__name" x={CTX.NAME_X} y={top + i * 16 + 10} textAnchor="end">
            {CT_NAMES[i]}
          </text>
          <Slots x={CTX.X0} y={top + i * 16} docs={docsOf([i])} pad={CT_MAX_LEN - n} />
        </g>
      ))}
      <text className="ctx__head" x={CTX.X0} y={low - 8}>
        {`打包进长 ${CT_MAX_LEN} 的行`}
      </text>
      {pack.map((idx, r) => {
        const used = idx.reduce((a, i) => a + CT_LENGTHS[i], 0);
        return (
          <g key={r} className="ctx__krow" data-row={r}>
            <text className="ctx__name" x={CTX.NAME_X} y={low + r * 16 + 10} textAnchor="end">
              {`行 ${r + 1}`}
            </text>
            <Slots x={CTX.X0} y={low + r * 16} docs={docsOf(idx)} pad={CT_MAX_LEN - used} />
          </g>
        );
      })}
      <text className="ctx__head" x={CTX.MASK_X} y={CTX.MASK_Y - 16}>
        第 1 行的掩码
      </text>
      {rowDocs.map((d, j) => (
        <text key={`c${j}`} className="ctx__s" x={CTX.MASK_X + j * CTX.SLOT + CTX.SLOT_IN / 2} y={CTX.MASK_Y - 4} textAnchor="middle">
          {CT_NAMES[d]}
        </text>
      ))}
      {rowDocs.map((d, i) => (
        <text key={`r${i}`} className="ctx__s" x={CTX.MASK_X - 6} y={CTX.MASK_Y + i * CTX.SLOT + 9} textAnchor="middle">
          {CT_NAMES[d]}
        </text>
      ))}
      <g className="ctx__mask" data-hl="mask">
        {mask.flatMap((r, i) => r.map((on, j) => (on ? <rect key={`${i}-${j}`} className="ctx__m ctx__m--on" x={CTX.MASK_X + j * CTX.SLOT} y={CTX.MASK_Y + i * CTX.SLOT} width={CTX.SLOT_IN} height={CTX.SLOT_IN} /> : null)))}
      </g>
      <g className="ctx__crossg">
        {cross.flatMap((r, i) => r.map((on, j) => (on ? <rect key={`${i}-${j}`} className="ctx__m ctx__m--cross" x={CTX.MASK_X + j * CTX.SLOT} y={CTX.MASK_Y + i * CTX.SLOT} width={CTX.SLOT_IN} height={CTX.SLOT_IN} /> : null)))}
      </g>
      <text className="ctx__name" x={CTX.MASK_X - 16} y={CTX.MASK_Y + row1.reduce((a, b) => a + b, 0) * CTX.SLOT + 18} textAnchor="end">
        位置
      </text>
      <g className="ctx__pos" data-hl="pos">
        {pos.map((p, j) => (
          <g key={j}>
            <rect className="ctx__slot ctx__slot--pos" x={CTX.MASK_X + j * CTX.SLOT} y={CTX.MASK_Y + row1.reduce((a, b) => a + b, 0) * CTX.SLOT + 8} width={CTX.SLOT_IN} height={CTX.SLOT_IN} />
            <text className="ctx__s" x={CTX.MASK_X + j * CTX.SLOT + CTX.SLOT_IN / 2} y={CTX.MASK_Y + row1.reduce((a, b) => a + b, 0) * CTX.SLOT + 17} textAnchor="middle">
              {String(p)}
            </text>
          </g>
        ))}
      </g>
    </g>
  );
}

export function ChatTemplateFigure({ step }: { step: number }) {
  if (!(Number.isInteger(step) && step >= 0 && step < CT_STEPS.length)) throw new Error(`step ${step} out of range`);
  return (
    <div className="ctx" data-step={step}>
      <Board width={CTX.W} height={CTX.H} label={`对话模板第 ${step + 1} 步：${CT_STEPS[step].title}`}>
        {step <= 3 && <Names />}
        {step === 0 && <Messages />}
        {step >= 1 && step <= 3 && <Tokens withRole={step >= 2} withLabel={step === 3} />}
        {step === 4 && <Packing />}
      </Board>
      <div className="ctx__read">
        {step === 0 && (
          <p className="ctx__row-read">
            消息：<b data-v="msgs">{`${CT_MESSAGES.length} 条`}</b>
            {`（system ${msgs.system}、user ${msgs.user}、assistant ${msgs.assistant}）`}
          </p>
        )}
        {step === 1 && (
          <>
            <p className="ctx__row-read">
              渲染以后：<b data-v="tokens">{`${tokens.length} 个 token`}</b>
            </p>
            <p className="ctx__row-read" data-hl="header">
              角色头：<b data-v="header">{`${nHeader} 个`}</b>
            </p>
            <p className="ctx__row-read" data-hl="eot">
              {`${CT_EOT}：`}
              <b data-v="eot">{`${nEot} 个`}</b>
            </p>
          </>
        )}
        {step === 2 && (
          <p className="ctx__row-read">
            按角色：<b data-v="roles">{`system ${roles.system}、user ${roles.user}、assistant ${roles.assistant}`}</b>
            {`，<bos> ${roles.bos} 个`}
          </p>
        )}
        {step === 3 && (
          <p className="ctx__row-read" data-hl="label">
            有标签：<b data-v="label">{`${nLab} 个（${pct(nLab, tokens.length)}）`}</b>
            {`，其余 ${tokens.length - nLab} 个是 ${CT_IGNORE}`}
          </p>
        )}
        {step === 4 && (
          <>
            <p className="ctx__row-read" data-hl="pad">
              {`各补到 ${CT_MAX_LEN}：`}
              <b data-v="pad">{`${padded.slots} 格，${padded.pad} 格是 padding`}</b>
            </p>
            <p className="ctx__row-read">
              打包：<b data-v="rows">{`${packed.rows} 行，${packed.pad} 格 padding`}</b>
            </p>
            <p className="ctx__row-read" data-hl="mask">
              第 1 行能看的格：<b data-v="mask">{`${ctCount(mask)} 个`}</b>
              {`，普通的因果掩码多放 ${ctCount(cross)} 个`}
            </p>
            <p className="ctx__row-read" data-hl="pos">
              位置编号：<b data-v="pos">{pos.join(' ')}</b>
            </p>
          </>
        )}
      </div>
    </div>
  );
}

export default function ChatTemplateStepper() {
  return (
    <Stepper
      label="一段两轮的对话怎样变成训练样本：消息列表、套上示意的模板、每个 token 的角色、只给助手的回答留标签，以及把几条样本打包进一行时的块对角掩码和位置编号"
      steps={CT_STEPS}
    >
      {(step) => <ChatTemplateFigure step={step} />}
    </Stepper>
  );
}
