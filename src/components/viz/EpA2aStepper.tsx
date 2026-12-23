import {
  EA_CF,
  EA_E,
  EA_EPG,
  EA_FEAT,
  EA_G,
  EA_K,
  EA_ROUTE,
  EA_STEP_COUNT,
  EA_T,
  EAX,
  eaCapacity,
  eaColSums,
  eaExpertLoads,
  eaGpuOf,
  eaHomeOf,
  eaMatrix,
  eaReadouts,
  eaRowSums,
  eaSendCounts,
  eaShown,
  eaxBarX,
  eaxBarY,
  eaxMatX,
  eaxMatY,
  eaxSegs,
  eaxTokX,
  type EaMat,
} from '../../lib/ep-a2a';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 7 步的标题和说明：机制照 2006.16668 v1、2412.19437 v2、2504.14960 v3 */
export const EA_STEPS: StepDef[] = [
  {
    title: '① 路由：每个 token 选 2 个 expert',
    caption:
      '4 张卡、8 个 expert、16 个 token。GPU 0 放 e0、e1，GPU 1 放 e2、e3，依此类推；t0 到 t3 在 GPU 0 上，t4 到 t7 在 GPU 1 上，依此类推（attention 照数据并行切，每张卡算自己的 token）。router 给 8 个 expert 打分、做 softmax，每个 token 取最大的 2 个。打分是假设的，偏向 e2（示意）。格子的颜色是那个 expert 所在的卡，虚线框表示 expert 就在 token 所在的卡上。',
  },
  {
    title: '② permute：按目的卡排好',
    caption:
      '每张卡有 4 × 2 = 8 份要送出去，每份是一个 token 的隐状态。先按 expert 所在的卡排成连续的 4 段，发给 GPU j 的就是第 j 段，all-to-all 才能一段一段地发（2504.14960 v3 §3.1.2 也是先做这一步重排）。t9 选的 e3、e2 都在 GPU 1，这里算两份，是上界：送到同一张卡上的几个 expert 时，实现可以只送一份。',
  },
  {
    title: '③ dispatch：一次 all-to-all',
    caption:
      '第 i 行第 j 列是 GPU i 发给 GPU j 的份数，也就是第 ② 步里 GPU i 的第 j 段。每张卡发出的都是 8 份（行的合计），收到的是它那两个 expert 的份数（列的合计），路由偏斜时各卡收到的差很多。对角线上的留在本卡，不过网络。每份按 DeepSeek-V3 的隐藏维度 7,168、BF16 算是 14 KiB。',
  },
  {
    title: '④ expert 计算：最忙的卡决定这一层多久',
    caption:
      '每张卡只算收到的份，各个 expert 各算各的，不用通信。e2 被 9 份选中，它所在的 GPU 1 要算 14 份，平均是 8 份；不丢 token 时，别的卡算完也要等 GPU 1。虚线是容量因子取 1 时的容量 C = ⌈1 × 2 × 16 / 8⌉ = 4，按容量丢 token 的做法会丢掉超出的 6 份（那个 token 少经过一个 expert）；DeepSeek-V3 训练时一个都不丢（2412.19437 v2 §2.1.2）。',
  },
  {
    title: '⑤ combine：反方向再一次 all-to-all',
    caption:
      '每张卡把算好的结果原路送回 token 所在的卡，份数矩阵正好是 dispatch 的转置。dispatch 时从别的卡收得最多的 GPU 1，现在往别的卡发得最多。每份的大小不变，过网络的份数也和 dispatch 一样。',
  },
  {
    title: '⑥ unpermute：放回原位，按门权重加起来',
    caption:
      '收回来的份按第 ② 步的逆排列放回原来的位置，每个 token 的 2 份按门权重加起来，就是这一层 MoE 的输出。门权重是 softmax 以后只留选中的 2 个、再除以它们的和，GShard（2006.16668 v1）的 top-2 也这样归一化。',
  },
  {
    title: '⑦ 反向：再两次 all-to-all',
    caption:
      '反向传播把这条路倒着走一遍。输出的梯度先按 dispatch 的方向送到 expert（combine 的反向），expert 算完梯度，再按 combine 的方向送回 token（dispatch 的反向）。一次 all-to-all 的梯度就是一次方向相反的 all-to-all，所以 MoE 层不重算时，训练时每层每一步有 4 次；DeepSeek-V3（2412.19437 v2）图 4 的通信那一行也是 dispatch、combine 的前向和反向各一次。',
  },
];

if (EA_STEPS.length !== EA_STEP_COUNT) throw new Error('EA_STEPS must match EA_STEP_COUNT');

const RD = eaReadouts();
const SEND = eaSendCounts(EA_ROUTE.idx);
const LOADS = eaExpertLoads(EA_ROUTE.idx);
const GPU_LOADS = eaColSums(SEND);
const BUSY = GPU_LOADS.indexOf(Math.max(...GPU_LOADS));
const CAP_Y = eaxBarY(eaCapacity(EA_T, EA_E, EA_K, EA_CF));
const GPUS = Array.from({ length: EA_G }, (_, g) => g);
const TOKENS = Array.from({ length: EA_T }, (_, t) => t);
const EXPERTS = Array.from({ length: EA_E }, (_, e) => e);
const [FEAT_A, FEAT_B] = EA_ROUTE.idx[EA_FEAT];

/** 每一步给读屏的说明（接在标题后面） */
export const EA_ARIA: readonly string[] = [
  `16\u00a0个 token 各选 2\u00a0个 expert，一共 ${RD.copies}\u00a0份`,
  `发给四张卡的份数 GPU\u00a00 ${RD.send[0]}，GPU\u00a01 ${RD.send[1]}，GPU\u00a02 ${RD.send[2]}，GPU\u00a03 ${RD.send[3]}`,
  `${RD.local}\u00a0份留在本卡，${RD.wire}\u00a0份过网络，共 ${RD.wireKiB}；${RD.recvGpu} 从别的卡收 ${RD.recvN}\u00a0份`,
  `每张卡算 ${RD.gpus}\u00a0份，${RD.busyGpu} 最忙，是平均的 ${RD.ratio}\u00a0倍；容量 ${RD.cap} 时超出 ${RD.over}\u00a0份`,
  `份数矩阵是 dispatch 的转置，${RD.backGpu} 往别的卡发 ${RD.backN}\u00a0份`,
  `t${EA_FEAT} 的门权重 ${RD.w1}、${RD.w2}`,
  `MoE 层不重算时每层每一步 ${RD.a2a}\u00a0次 all-to-all，过网络 ${RD.wire4}\u00a0份、${RD.wire4KiB}`,
];

const MAT_TITLE: Record<Exclude<EaMat, 'none'>, string> = {
  dispatch: 'dispatch 的份数（行发，列收）',
  combine: 'combine 的份数（行发，列收）',
  bwd: '反向第一次的份数（和 dispatch 同向）',
};

/** 一个格子：看得见的矩形和正中的文字，都不接指针（接指针的透明矩形另外画在整组的最后） */
function Cell({ cls, x, y, w, h, text }: { cls: string; x: number; y: number; w: number; h: number; text: string }) {
  return (
    <>
      <rect className={cls} x={x} y={y} width={w} height={h} rx={2} />
      <text className="eax__ctext" x={x + w / 2} y={y + h / 2} textAnchor="middle" dominantBaseline="central">
        {text}
      </text>
    </>
  );
}

/**
 * 第 step 步（从 0 起）：上面是四张卡的 token（每个 token 两格，写着它选的 expert），第 ② 步起是按目的卡排好的段，第 ⑥ 步起是放回原位的输出；
 * 下面左边是份数矩阵（③④ dispatch，⑤⑥ combine，⑦ 反向的第一次），右边是每个 expert 收到的份数（第 ④ 步起）。
 * 颜色都是 expert 所在的卡：token 的格子、段是目的卡，dispatch 的矩阵按列（收的卡），combine 的按行（发的卡），柱是 expert 自己的卡；虚线框是留在本卡、不过网络的份。
 * 联动 key：route（token 的格子）、permute（段）、unpermute（输出）、dispatch / combine / bwd（矩阵的格子）、expert（柱），各有一行读数和解法里的一两行代码。
 * 看得见的图元不接指针，接指针的是每个格子上面一样大的透明矩形（eax__hit），所以指着哪个格子就点亮它那一组。
 */
export function EpA2aFigure({ step }: { step: number }) {
  const sh = eaShown(step);
  const mat = sh.mat === 'none' ? null : eaMatrix(sh.mat);
  const tokCells = TOKENS.flatMap((t) =>
    EA_ROUTE.idx[t].map((e, slot) => ({ t, e, slot, x: eaxTokX(t), y: EAX.CELL_Y[slot], local: eaGpuOf(e) === eaHomeOf(t) })),
  );
  const segs = GPUS.flatMap((g) => eaxSegs(g, SEND).map((s) => ({ ...s, g })));
  return (
    <div className="eax" data-step={step} data-mat={sh.mat}>
      <Board width={EAX.W} height={EAX.H} label={`专家并行第 ${step + 1} 步，${EA_STEPS[step].title}；${EA_ARIA[step]}`}>
        {GPUS.map((g) => (
          <g key={g} className="eax__head">
            <rect className={`eax__sw eax__c${g}`} x={EAX.PX + g * EAX.PSTEP} y={EAX.HEAD_Y - EAX.SW + 1} width={EAX.SW} height={EAX.SW} />
            <text className="eax__gpu" x={EAX.PX + g * EAX.PSTEP + EAX.SW + 3} y={EAX.HEAD_Y}>
              {`GPU ${g} · e${g * EA_EPG} e${g * EA_EPG + 1}`}
            </text>
          </g>
        ))}
        {TOKENS.map((t) => (
          <text key={t} className="eax__tok" x={eaxTokX(t) + EAX.TW / 2} y={EAX.TOK_Y} textAnchor="middle">
            {`t${t}`}
          </text>
        ))}
        <g className="eax__route" data-hl="route">
          {tokCells.map((c) => (
            <Cell key={`${c.t}-${c.slot}`} cls={`eax__cell eax__c${eaGpuOf(c.e)}${c.local ? ' eax__cell--local' : ''}`} x={c.x} y={c.y} w={EAX.TW} h={EAX.CELL_H} text={`e${c.e}`} />
          ))}
          {tokCells.map((c) => (
            <rect key={`h${c.t}-${c.slot}`} className="eax__hit" x={c.x} y={c.y} width={EAX.TW} height={EAX.CELL_H} />
          ))}
        </g>
        {sh.perm && (
          <>
            <text className="eax__title" x={EAX.PX} y={EAX.PERM_TITLE_Y}>
              按目的卡排好、要发出去的份（格里是份数）
            </text>
            <g className="eax__perm" data-hl="permute">
              {segs.map((s) => (
                <Cell key={`${s.g}-${s.dst}`} cls={`eax__seg eax__c${s.dst}${s.dst === s.g ? ' eax__seg--local' : ''}`} x={s.x} y={EAX.PERM_Y} w={s.w} h={EAX.PERM_H} text={String(s.n)} />
              ))}
              {segs.map((s) => (
                <rect key={`h${s.g}-${s.dst}`} className="eax__hit" x={s.x} y={EAX.PERM_Y} width={s.w} height={EAX.PERM_H} />
              ))}
            </g>
          </>
        )}
        {sh.out && (
          <>
            <text className="eax__title" x={EAX.PX} y={EAX.OUT_TITLE_Y}>
              收回来、放回原位、按门权重加起来的输出
            </text>
            <g className="eax__out" data-hl="unpermute">
              {TOKENS.map((t) => (
                <Cell key={t} cls="eax__ocell" x={eaxTokX(t)} y={EAX.OUT_Y} w={EAX.TW} h={EAX.OUT_H} text={`y${t}`} />
              ))}
              {TOKENS.map((t) => (
                <rect key={`h${t}`} className="eax__hit" x={eaxTokX(t)} y={EAX.OUT_Y} width={EAX.TW} height={EAX.OUT_H} />
              ))}
            </g>
          </>
        )}
        {mat && sh.mat !== 'none' && (
          <>
            <text className="eax__title" x={EAX.PX} y={EAX.MAT_TITLE_Y}>
              {MAT_TITLE[sh.mat]}
            </text>
            {GPUS.map((j) => (
              <text key={`c${j}`} className="eax__label" x={eaxMatX(j) + EAX.MW / 2} y={EAX.MCOL_Y} textAnchor="middle">
                {`GPU ${j}`}
              </text>
            ))}
            {GPUS.map((i) => (
              <text key={`r${i}`} className="eax__label" x={EAX.MX - 4} y={eaxMatY(i) + EAX.MH / 2} textAnchor="end" dominantBaseline="central">
                {`GPU ${i}`}
              </text>
            ))}
            <text className="eax__label" x={EAX.MSUM_X} y={EAX.MCOL_Y} textAnchor="middle">
              发
            </text>
            {eaRowSums(mat).map((n, i) => (
              <text key={`rs${i}`} className="eax__sum" x={EAX.MSUM_X} y={eaxMatY(i) + EAX.MH / 2} textAnchor="middle" dominantBaseline="central">
                {String(n)}
              </text>
            ))}
            <text className="eax__label" x={EAX.MX - 4} y={EAX.MSUM_Y} textAnchor="end">
              收
            </text>
            {eaColSums(mat).map((n, j) => (
              <text key={`cs${j}`} className="eax__sum" x={eaxMatX(j) + EAX.MW / 2} y={EAX.MSUM_Y} textAnchor="middle">
                {String(n)}
              </text>
            ))}
            <g className="eax__mat" data-hl={sh.mat}>
              {mat.flatMap((row, i) =>
                row.map((n, j) => (
                  <Cell key={`${i}-${j}`} cls={`eax__mcell eax__c${sh.mat === 'combine' ? i : j}${i === j ? ' eax__mcell--local' : ''}`} x={eaxMatX(j)} y={eaxMatY(i)} w={EAX.MW} h={EAX.MH} text={String(n)} />
                )),
              )}
              {mat.flatMap((row, i) => row.map((_, j) => <rect key={`h${i}-${j}`} className="eax__hit" x={eaxMatX(j)} y={eaxMatY(i)} width={EAX.MW} height={EAX.MH} />))}
            </g>
          </>
        )}
        {sh.expert && (
          <>
            <text className="eax__title" x={EAX.EX} y={EAX.MAT_TITLE_Y}>
              {`每个 expert 收到的份数（虚线是容量 ${RD.cap}）`}
            </text>
            <line className="eax__cap" x1={EAX.CAP_X0} y1={CAP_Y} x2={EAX.CAP_X1} y2={CAP_Y} />
            <g className="eax__exp" data-hl="expert">
              {EXPERTS.map((e) => (
                <rect key={e} className={`eax__bar eax__c${eaGpuOf(e)}`} x={eaxBarX(e)} y={eaxBarY(LOADS[e])} width={EAX.BW} height={LOADS[e] * EAX.EUNIT} />
              ))}
              {EXPERTS.map((e) => (
                <text key={`n${e}`} className="eax__count" x={eaxBarX(e) + EAX.BW / 2} y={eaxBarY(LOADS[e]) - 3} textAnchor="middle">
                  {String(LOADS[e])}
                </text>
              ))}
              {EXPERTS.map((e) => (
                <rect key={`h${e}`} className="eax__hit" x={eaxBarX(e)} y={eaxBarY(LOADS[e])} width={EAX.BW} height={LOADS[e] * EAX.EUNIT} />
              ))}
            </g>
            {EXPERTS.map((e) => (
              <text key={`e${e}`} className="eax__elabel" x={eaxBarX(e) + EAX.BW / 2} y={EAX.ELABEL_Y} textAnchor="middle">
                {`e${e}`}
              </text>
            ))}
            {GPUS.map((g) => (
              <text key={`g${g}`} className={g === BUSY ? 'eax__glabel eax__glabel--max' : 'eax__glabel'} x={EAX.EX + g * EAX.ESTEP + (EAX.EPAIR + EAX.BW) / 2} y={EAX.GLABEL_Y} textAnchor="middle">
                {`GPU ${g} ${GPU_LOADS[g]}\u00a0份`}
              </text>
            ))}
          </>
        )}
        <g className="eax__key">
          <rect className="eax__chip" x={EAX.PX} y={EAX.LEGEND_Y - 8} width={12} height={9} rx={2} />
          <text className="eax__name" x={EAX.PX + 16} y={EAX.LEGEND_Y}>
            颜色是 expert 所在的卡；虚线框是 expert 就在本卡上，这一份不过网络
          </text>
        </g>
      </Board>
      <div className="eax__read mono">
        <p className="eax__row" data-hl="route">
          {'16\u00a0个 token 各选 2\u00a0个 expert，一共 '}
          <b data-v="copies">{RD.copies}</b>
          {'\u00a0份；8\u00a0个 expert 平均各 '}
          <b data-v="perExpert">{RD.perExpert}</b>
          {'\u00a0份，4\u00a0张卡平均各 '}
          <b data-v="perGpu">{RD.perGpu}</b>
          {'\u00a0份'}
        </p>
        {sh.perm && (
          <p className="eax__row" data-hl="permute">
            {'每张卡发给 GPU\u00a00 / 1 / 2 / 3 的份数：'}
            {GPUS.map((g) => (
              <span key={g}>
                {`${g === 0 ? '' : '，'}GPU\u00a0${g}\u00a0`}
                <b data-v={`send${g}`}>{RD.send[g]}</b>
              </span>
            ))}
          </p>
        )}
        {sh.mat !== 'none' && (
          <p className="eax__row" data-hl="dispatch">
            {'dispatch：对角线上的 '}
            <b data-v="local">{RD.local}</b>
            {'\u00a0份留在本卡，'}
            <b data-v="wire">{RD.wire}</b>
            {'\u00a0份过网络，每份 '}
            <b data-v="copyKiB">{RD.copyKiB}</b>
            {'（7,168\u00a0个 BF16），共 '}
            <b data-v="wireKiB">{RD.wireKiB}</b>
            {'；从别的卡收得最多的是 '}
            <b data-v="recvGpu">{RD.recvGpu}</b>
            {'，'}
            <b data-v="recvN">{RD.recvN}</b>
            {'\u00a0份（'}
            <b data-v="recvKiB">{RD.recvKiB}</b>
            {'），平均每张卡 '}
            <b data-v="recvMean">{RD.recvMean}</b>
            {'\u00a0份'}
          </p>
        )}
        {sh.expert && (
          <p className="eax__row" data-hl="expert">
            {'每个 expert 收到 '}
            <b data-v="experts">{RD.experts}</b>
            {'\u00a0份，每张卡 '}
            <b data-v="gpus">{RD.gpus}</b>
            {'\u00a0份；'}
            <b data-v="busyGpu">{RD.busyGpu}</b>
            {' 要算 '}
            <b data-v="busyN">{RD.busyN}</b>
            {'\u00a0份，是平均的 '}
            <b data-v="ratio">{RD.ratio}</b>
            {'\u00a0倍；容量因子取 1 时 C = '}
            <b data-v="cap">{RD.cap}</b>
            {'，超出的有 '}
            <b data-v="over">{RD.over}</b>
            {'\u00a0份'}
          </p>
        )}
        {step >= 4 && (
          <p className="eax__row" data-hl="combine">
            {'combine：份数矩阵是 dispatch 的转置，往别的卡发得最多的是 '}
            <b data-v="backGpu">{RD.backGpu}</b>
            {'，'}
            <b data-v="backN">{RD.backN}</b>
            {'\u00a0份；过网络的份数、字节数和 dispatch 一样'}
          </p>
        )}
        {sh.out && (
          <p className="eax__row" data-hl="unpermute">
            {`t${EA_FEAT} 的门：softmax 以后 e${FEAT_A} `}
            <b data-v="p1">{RD.p1}</b>
            {`、e${FEAT_B} `}
            <b data-v="p2">{RD.p2}</b>
            {'，只留这两个、再除以它们的和，得 '}
            <b data-v="w1">{RD.w1}</b>
            {'、'}
            <b data-v="w2">{RD.w2}</b>
            {`；y${EA_FEAT} 就是 e${FEAT_A}、e${FEAT_B} 的输出按这两个权重相加（e${FEAT_A} 那份从 GPU\u00a0${eaGpuOf(FEAT_A)} 回来，e${FEAT_B} 那份没离开 GPU\u00a0${eaGpuOf(FEAT_B)}）`}
          </p>
        )}
        {step === 6 && (
          <p className="eax__row" data-hl="bwd">
            {'MoE 层不重算时，训练时每层每一步 '}
            <b data-v="a2a">{RD.a2a}</b>
            {'\u00a0次 all-to-all，过网络 '}
            <b data-v="wire4">{RD.wire4}</b>
            {'\u00a0份、'}
            <b data-v="wire4KiB">{RD.wire4KiB}</b>
            {'，平均每个 token '}
            <b data-v="perTok">{RD.perTok}</b>
          </p>
        )}
      </div>
      <p className="eax__note">
        示意：16 个 token 的 router 打分是假设的（偏向 e2），份数和字节数按这张表精确算出。每份是一个 token 的隐状态，按 DeepSeek-V3 的隐藏维度 7,168、BF16 算是 14,336 字节，就是 14 KiB（1 KiB 是 1,024 字节）；第 ⑦ 步的 4 次都按 BF16 算。一个 token 选了同一张卡上的两个 expert 时算两份（t9），是上界。容量线只是对照，图里的几步都不丢 token。
      </p>
    </div>
  );
}

/** expert-parallel 页「图示」的分步动画：一层 MoE 在 4 张卡上的路由、dispatch、expert 计算、combine 和反向 */
export default function EpA2aStepper() {
  return (
    <Stepper
      label="专家并行的一层 MoE：4 张卡、8 个 expert、16 个 token，每个 token 选 2 个；依次看路由、按目的卡排好、dispatch、expert 计算、combine、放回原位加权，最后是反向的两次 all-to-all"
      steps={EA_STEPS}
    >
      {(step) => <EpA2aFigure step={step} />}
    </Stepper>
  );
}
