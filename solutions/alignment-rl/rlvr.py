"""数学题的规则验证器（纯 Python）：取回答里最后一个 \\boxed{…}，规范化后和标准答案比较，答对得 1，否则 0。"""

import re
from fractions import Fraction


# @region:main
def last_boxed(text):
    # @step:1 找最后一个 \boxed{，按花括号配对取出里面的内容；没有或没闭合时返回 None
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i = start + len("\\boxed{")
    # ⚠️ 不能用第一个 `}` 截断：`\boxed{\frac{1}{2}}` 里的第一个 `}` 属于 `\frac`
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None


def normalize(ans):
    # @step:2 规范化：去掉首尾的空白、句号、美元符号，去掉 \left \right，\dfrac \tfrac 统一成 \frac，删掉所有空白
    ans = ans.strip().rstrip(".").strip("$")
    ans = re.sub(r"\\(left|right)(?![A-Za-z])", "", ans)  # 只去掉 \left( 这类，不动 \leftarrow
    for a, b in (("\\dfrac", "\\frac"), ("\\tfrac", "\\frac")):
        ans = ans.replace(a, b)
    return re.sub(r"\s+", "", ans)


def as_number(ans):
    # @step:3 能当成数的转成精确的分数：整数、小数、a/b、\frac{a}{b}
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(\d+)\}", ans)
    # ⚠️ 只把整数、小数和 a/b 交给 Fraction：它也认指数写法，「1e10000000」会真的去算 10 的一千万次方，卡住打分
    if not m and not re.fullmatch(r"-?(\d+(\.\d+)?|\.\d+)(/\d+)?", ans):
        return None
    try:
        if m:
            return (-1 if m.group(1) else 1) * Fraction(int(m.group(2)), int(m.group(3)))
        return Fraction(ans)  # Fraction("0.5")、Fraction("3/4")、Fraction("-2")
    except (ValueError, ZeroDivisionError):  # \frac{1}{0}、1/0
        return None


def is_equiv(pred, gold):
    a, b = normalize(pred), normalize(gold)
    if a == b:
        return True
    x, y = as_number(a), as_number(b)
    # ⚠️ 规则只认识它写到的形式：\sqrt{4} 和 2 在数学上相等，这里判成不等（漏判）
    return x is not None and x == y


def verify(response, gold, one_answer=True):
    # @step:4 打分：回答里要恰好有一个答案框；没有答案框（格式不对）就是 0 分
    # 💡 两个框都写、只看最后一个时不会多得分，但没给出确定答案也判对（误判）；要是改成「任一个框对就给分」，都框起来就能蒙分。所以默认要求只有一个
    if one_answer and response.count("\\boxed{") > 1:
        return 0.0
    pred = last_boxed(response)
    if pred is None:
        return 0.0
    return 1.0 if is_equiv(pred, gold) else 0.0  # @hl:reward
# @endregion
