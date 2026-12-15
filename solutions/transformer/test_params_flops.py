import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from glu_ffn import swiglu_hidden
from params_flops import count_params, train_days, train_flops


def llama(d, layers, vocab, heads, kv_heads, d_ff, tied=False, head_dim=None):
    return dict(d=d, layers=layers, vocab=vocab, heads=heads, kv_heads=kv_heads, head_dim=head_dim or d // heads, d_ff=d_ff, gated=True, tied=tied, norm="rms")


# 配置来自各自 Hugging Face 仓库的 config.json；FFN 隐藏维度用 glu-ffn 那一页的 swiglu_hidden 算
LLAMA2_7B = llama(4096, 32, 32000, 32, 32, swiglu_hidden(4096, 256))
LLAMA3_8B = llama(4096, 32, 128256, 32, 8, swiglu_hidden(4096, 1024, 1.3))
LLAMA32_1B = llama(2048, 16, 128256, 32, 8, 8192, tied=True)
QWEN25_05B = dict(llama(896, 24, 151936, 14, 2, 4864, tied=True), qkv_bias=True)
GPT2 = dict(d=768, layers=12, vocab=50257, heads=12, kv_heads=12, head_dim=64, d_ff=3072, gated=False, tied=True, norm="ln", bias=True, positions=1024)
GPT2_MEDIUM = dict(GPT2, d=1024, layers=24, heads=16, kv_heads=16, d_ff=4096)


@pytest.mark.parametrize(
    "cfg, total",
    [
        # GPT-2 的 safetensors 里还有每层一个 1024×1024 的 attention mask 缓冲区，不是参数，已经减掉
        (GPT2, 124_439_808),
        (GPT2_MEDIUM, 354_823_168),
        (LLAMA2_7B, 6_738_415_616),
        (LLAMA3_8B, 8_030_261_248),
        (LLAMA32_1B, 1_235_814_400),
        (QWEN25_05B, 494_032_768),
    ],
    ids=["gpt2", "gpt2-medium", "llama2-7b", "llama3-8b", "llama3.2-1b", "qwen2.5-0.5b"],
)
def test_matches_the_totals_on_hugging_face(cfg, total):
    assert count_params(cfg) == total


def test_a_layer_is_12d2_and_llama3_8b_is_13d2():
    d = 512
    mha = dict(d=d, layers=1, vocab=0, heads=8, kv_heads=8, head_dim=64, d_ff=4 * d, gated=False, tied=True, norm="rms")
    assert count_params(mha) - 3 * d == 12 * d * d  # 去掉 3 个 norm
    assert LLAMA2_7B["d_ff"] == 11008 and LLAMA3_8B["d_ff"] == 14336
    per_layer = (count_params(dict(LLAMA3_8B, layers=1, vocab=0)) - 3 * 4096) / 4096**2
    assert per_layer == 13


class TinyLlama(nn.Module):
    """一个最小的 Llama 式模型，只用来数参数和 FLOPs：GQA、SwiGLU、RMSNorm，可选共享输出矩阵"""

    def __init__(self, cfg):
        super().__init__()
        d, q, kv = cfg["d"], cfg["heads"] * cfg["head_dim"], cfg["kv_heads"] * cfg["head_dim"]
        self.cfg = cfg
        self.emb = nn.Embedding(cfg["vocab"], d)
        self.layers = nn.ModuleList()
        for _ in range(cfg["layers"]):
            layer = nn.ModuleDict(
                dict(
                    wq=nn.Linear(d, q, bias=False), wk=nn.Linear(d, kv, bias=False), wv=nn.Linear(d, kv, bias=False), wo=nn.Linear(q, d, bias=False),
                    gate=nn.Linear(d, cfg["d_ff"], bias=False), up=nn.Linear(d, cfg["d_ff"], bias=False), down=nn.Linear(cfg["d_ff"], d, bias=False),
                    n1=nn.RMSNorm(d), n2=nn.RMSNorm(d),
                )
            )
            self.layers.append(layer)
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, cfg["vocab"], bias=False)
        if cfg["tied"]:
            self.head.weight = self.emb.weight

    def forward(self, ids):
        c = self.cfg
        B, T = ids.shape
        h = self.emb(ids)
        mask = torch.ones(T, T, dtype=torch.bool).tril()
        for m in self.layers:
            x = m["n1"](h)
            q = m["wq"](x).view(B, T, c["heads"], c["head_dim"]).transpose(1, 2)
            k = m["wk"](x).view(B, T, c["kv_heads"], c["head_dim"]).transpose(1, 2)
            v = m["wv"](x).view(B, T, c["kv_heads"], c["head_dim"]).transpose(1, 2)
            rep = c["heads"] // c["kv_heads"]
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
            s = (q @ k.transpose(-2, -1)) / c["head_dim"] ** 0.5  # 完整的 T×T，再 mask
            a = s.masked_fill(~mask, float("-inf")).softmax(-1) @ v
            h = h + m["wo"](a.transpose(1, 2).reshape(B, T, -1))
            x = m["n2"](h)
            h = h + m["down"](F.silu(m["gate"](x)) * m["up"](x))
        return self.head(self.norm(h))


TINY = llama(64, 2, 100, 4, 2, swiglu_hidden(64, 32))


@pytest.mark.parametrize("tied", [False, True])
def test_count_matches_a_pytorch_module(tied):
    cfg = dict(TINY, tied=tied)
    model = TinyLlama(cfg)
    # parameters() 只数一次共享的矩阵
    assert count_params(cfg) == sum(p.numel() for p in model.parameters())


@pytest.mark.parametrize("extra", [dict(tied=False), dict(tied=True), dict(tied=False, head_dim=32)])
def test_train_flops_match_pytorch_flop_counter(extra):
    # 一步前向加反向，FlopCounterMode 只数矩阵乘（一次乘加算 2），正好是 train_flops 的口径
    # head_dim=32 那一组 query 的总维度 4×32 = 128 不等于 d = 64，能抓住把 q 写成 d 的错误
    cfg, B, T = dict(TINY, **extra), 2, 16
    torch.manual_seed(0)
    model = TinyLlama(cfg)
    ids = torch.randint(0, cfg["vocab"], (B, T))
    with FlopCounterMode(display=False) as counter:
        logits = model(ids)
        F.cross_entropy(logits.flatten(0, 1), ids.flatten()).backward()
    assert counter.get_total_flops() == train_flops(cfg, tokens=B * T, seq_len=T)


def test_the_context_term_grows_with_the_sequence_length():
    D = 1_000_000
    extra = train_flops(LLAMA2_7B, D, 8192) - train_flops(LLAMA2_7B, D, 4096)
    assert extra == 12 * 32 * 4096 * 4096 * D


def test_llama2_7b_implies_about_39_percent_mfu():
    # Llama 2 论文：7B 训 2.0T token，184,320 个 A100-80GB GPU 小时；A100 的矩阵乘峰值按 312e12 FLOPs/s 算（PaLM 附录 B 用的数）
    N, D, gpu_hours, peak = count_params(LLAMA2_7B), 2.0e12, 184_320, 312e12
    six_nd = 6 * N * D
    assert six_nd == pytest.approx(8.086e22, rel=1e-3)
    mfu = six_nd / (gpu_hours * 3600 * peak)
    assert mfu == pytest.approx(0.3906, abs=1e-4)
    # 按 train_flops 的口径（去掉输入嵌入、加上 4096 上下文的 attention），同样的时间对应约 44.5%
    assert train_flops(LLAMA2_7B, D, 4096) / (gpu_hours * 3600 * peak) == pytest.approx(0.4452, abs=1e-4)
    # 反过来：知道 MFU，就能估出要多少卡天
    assert train_days(six_nd, 1, peak, mfu) * 24 == pytest.approx(gpu_hours)
