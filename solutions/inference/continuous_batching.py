"""离散时间的调度模拟器：一张 GPU，一步一步跑，每一步的时间 = c0 + c1 × 这一步处理的 token 数（假设的线性模型）。
三种策略：static（请求级的静态 batch）、iteration（迭代级调度，新请求的整段 prompt 插进正在 decode 的那一步）、
chunked（chunked prefill：每一步先放 decode，再用 prefill 块把 token 预算填满）。纯 Python。
continuous-batching 页的图用的是同一个模拟器、同一组请求，读数和图里一样。"""


# @region:main
def simulate(requests, policy, slots=3, budget=96, c0=2.0, c1=0.0625):
    # @step:1 每个请求：到达时间、prompt 长度、输出长度（含 prefill 产出的第一个 token）；按到达顺序排队
    reqs = [dict(r, done_prefill=0, out=[], admit=None, release=None) for r in requests]
    waiting, running, steps, t = list(reqs), [], [], 0.0
    while waiting or running:
        # @step:2 加入：static 等整批都结束才收下一批；另外两种每一步开始前都把空位补满
        if policy != "static" or not running:
            while waiting and len(running) < slots and waiting[0]["arrival"] <= t:
                r = waiting.pop(0)  # @hl:join
                r["admit"] = t
                running.append(r)
        if not running:
            t = waiting[0]["arrival"]
            continue
        # @step:3 这一步做什么：decode 每个请求 1 个 token；prefill 整段（static、iteration）或按预算切块（chunked）
        work = [(r, 1) for r in running
                if r["done_prefill"] == r["prompt"] and len(r["out"]) < r["output"]]
        used = len(work)
        for r in running:
            left = r["prompt"] - r["done_prefill"]
            if left == 0:
                continue
            take = left if policy != "chunked" else min(left, budget - used)  # @hl:chunk
            if take > 0:
                work.append((r, take))
                used += take
        # @step:4 这一步的时间只看 token 数；做完 prompt 的请求在这一步末尾出第一个 token
        end = t + c0 + c1 * used
        for r, n in work:
            if r["done_prefill"] < r["prompt"]:
                r["done_prefill"] += n
                if r["done_prefill"] < r["prompt"]:
                    continue
            r["out"].append(end)
        steps.append((t, end, used))
        t = end
        # @step:5 出完最后一个 token 的请求离开；static 里先做完的请求占着位置，等整批结束才一起释放
        # ⚠️ 不要一边遍历 running 一边删：先收集要离开的，再逐个删，static 里也要复制一份再删
        finished = [r for r in running if len(r["out"]) == r["output"]]
        if policy == "static":
            finished = list(running) if len(finished) == len(running) else []
        for r in finished:
            r["release"] = t
            running.remove(r)
    return reqs, steps


def ttft(r):
    return r["out"][0] - r["arrival"]


def max_gap(r):
    # 💡 相邻两个输出 token 的最大间隔：被别人的 prefill 卡住的那一步会让它变大
    return max(b - a for a, b in zip(r["out"], r["out"][1:]))  # @hl:gap
# @endregion
