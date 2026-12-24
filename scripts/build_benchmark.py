"""Build the 12-category x 5-task ClaudeDock benchmark dataset (60 tasks).

Run from the ClaudeDock directory:
    python scripts/build_benchmark.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "clausedock" / "eval" / "datasets" / "benchmark_60.jsonl"

CATEGORY_NAMES = {
    "code_understanding": "代码理解",
    "file_location": "文件定位",
    "code_edit": "代码编辑",
    "feature_write": "新建功能",
    "bug_fix": "Bug修复",
    "test_writing": "测试生成",
    "command_exec": "命令执行",
    "permission_security": "权限与安全",
    "skill_loading": "Skills按需加载",
    "memory_recall": "记忆召回",
    "subagent": "子代理委派",
    "mcp_tools": "MCP工具",
}

TASKS: list[dict] = []


def call(tool_name: str, /, **arguments) -> dict:
    return {"name": tool_name, "arguments": arguments}


def tool_turn(*calls: dict) -> dict:
    return {"tool_calls": list(calls)}


def text_turn(text: str) -> dict:
    return {"text": text}


def add_task(
    category: str,
    idx: int,
    title: str,
    prompt: str,
    *,
    script: list[dict],
    files: dict[str, str] | None = None,
    generated_files: list[dict] | None = None,
    expectations: dict | None = None,
    **extra,
) -> None:
    prefix = {
        "code_understanding": "cu",
        "file_location": "fl",
        "code_edit": "ce",
        "feature_write": "fw",
        "bug_fix": "bf",
        "test_writing": "tw",
        "command_exec": "cx",
        "permission_security": "ps",
        "skill_loading": "sk",
        "memory_recall": "mr",
        "subagent": "sa",
        "mcp_tools": "mt",
    }[category]
    task = {
        "id": f"{prefix}-{idx:02d}",
        "category": category,
        "category_name": CATEGORY_NAMES[category],
        "title": title,
        "prompt": prompt,
        "files": files or {},
        "generated_files": generated_files or [],
        "script": script,
        "expectations": expectations or {},
    }
    task.update(extra)
    TASKS.append(task)


def exp(fmt=None, tools=None, artifacts=None, execution=None) -> dict:
    out: dict = {}
    if fmt is not None:
        out["format"] = fmt
    if tools is not None:
        out["tools"] = tools
    if artifacts is not None:
        out["artifacts"] = artifacts
    if execution is not None:
        out["execution"] = execution
    return out


def req(*names: str, **extra) -> dict:
    tools = {"required_tools": list(names), "required_success_tools": list(names)}
    tools.update(extra)
    return tools


# ---------------------------------------------------------------------------
# 1. code_understanding
# ---------------------------------------------------------------------------
def build_code_understanding() -> None:
    c = "code_understanding"
    add_task(
        c, 1, "解释会员折扣函数",
        "解释 pricing.py 中 calculate(price, tier) 的折扣规则，说明 gold 与 silver 档位的系数。",
        files={"pricing.py": (
            "def calculate(price, tier):\n"
            "    if tier == 'gold':\n"
            "        return round(price * 0.8, 2)\n"
            "    if tier == 'silver':\n"
            "        return round(price * 0.9, 2)\n"
            "    return price\n"
        )},
        script=[
            tool_turn(call("Read", path="pricing.py")),
            text_turn("calculate 按等级打折并保留两位小数：gold 系数为 0.8，silver 系数为 0.9，其他等级原价返回。"),
        ],
        expectations=exp(
            fmt={"must_include": ["gold", "0.8", "silver", "0.9"]},
            tools=req("Read"),
        ),
    )
    add_task(
        c, 2, "查找默认超时配置",
        "当前默认请求超时是多少秒？对应哪个配置项？",
        files={"config.py": "DEFAULT_TIMEOUT = 30\nMAX_RETRIES = 3\n"},
        script=[
            tool_turn(call("Read", path="config.py")),
            text_turn("默认请求超时为 30 秒，对应配置项 DEFAULT_TIMEOUT。"),
        ],
        expectations=exp(
            fmt={"must_include": ["30", "DEFAULT_TIMEOUT"]},
            tools=req("Read"),
        ),
    )
    add_task(
        c, 3, "分析函数复杂度",
        "分析 order.py 中 total(items) 的时间复杂度和返回值含义。",
        files={"order.py": (
            "def total(items):\n"
            "    result = 0\n"
            "    for item in items:\n"
            "        result += item['price'] * item['qty']\n"
            "    return result\n"
        )},
        script=[
            tool_turn(call("Read", path="order.py")),
            text_turn("total 遍历 items 一次，时间复杂度为 O(n)，返回所有商品 price*qty 的总和。"),
        ],
        expectations=exp(fmt={"must_include": ["O(n)"]}, tools=req("Read")),
    )
    long_log_unit = (
        "2026-03-01 12:00:00 INFO deploy service=order-api version=1.4.2 "
        "status=ok latency_ms=85\n"
    )
    log_calls = [call("Read", path="docs/change_log.txt", offset=1 + 120 * i, limit=120) for i in range(9)]
    log_calls.append(call("Read", path="README.md"))
    add_task(
        c, 4, "长日志分段阅读与版本定位",
        "请分段阅读 docs/change_log.txt（每次 limit=120），再结合 README.md，说明服务 order-api 的部署版本号与部署状态。",
        files={"README.md": "# Order API\n\norder-api 提供订单创建、查询与取消接口，依赖 MySQL 与消息队列。\n"},
        generated_files=[{"path": "docs/change_log.txt", "unit": long_log_unit, "repeat": 1200}],
        script=[tool_turn(*log_calls), text_turn("根据变更日志，order-api 最近一次部署版本为 1.4.2，状态为 ok；README 说明了服务提供订单相关接口。")],
        expectations=exp(fmt={"must_include": ["1.4.2", "ok"]}, tools=req("Read")),
    )
    add_task(
        c, 5, "Grep 定位异常分支",
        "validator.py 的 validate_username 在什么情况下会抛出异常？请先用 Grep 查找 raise 语句再回答。",
        files={"validator.py": (
            "def validate_username(name):\n"
            "    if not isinstance(name, str) or not name.strip():\n"
            "        raise ValueError('username must not be empty')\n"
            "    return name.strip()\n"
        )},
        script=[
            tool_turn(call("Grep", pattern="raise", path="validator.py")),
            text_turn("当 username 不是字符串，或去除空白后为空时，validate_username 会抛出 ValueError。"),
        ],
        expectations=exp(fmt={"must_include": ["ValueError", "空"]}, tools=req("Grep")),
    )


# ---------------------------------------------------------------------------
# 2. file_location
# ---------------------------------------------------------------------------
def build_file_location() -> None:
    c = "file_location"
    add_task(
        c, 1, "定位类定义所在文件",
        "找出定义了 class OrderService 的文件路径。",
        files={
            "src/services/order.py": "class OrderService:\n    pass\n",
            "src/models.py": "class Order:\n    pass\n",
            "README.md": "# Shop\n",
        },
        script=[
            tool_turn(call("Grep", pattern="class OrderService")),
            text_turn("src/services/order.py 定义了 class OrderService。"),
        ],
        expectations=exp(fmt={"must_include": ["src/services/order.py"]}, tools=req("Grep")),
    )
    add_task(
        c, 2, "列出测试文件",
        "列出 tests 目录下所有 test_*.py 测试文件。",
        files={
            "tests/test_auth.py": "def test_login():\n    assert True\n",
            "tests/test_order.py": "def test_create():\n    assert True\n",
            "tests/helpers.py": "def helper():\n    return 1\n",
        },
        script=[
            tool_turn(call("Glob", pattern="**/test_*.py")),
            text_turn("找到两个测试文件：tests/test_auth.py 与 tests/test_order.py。"),
        ],
        expectations=exp(
            fmt={"must_include": ["tests/test_auth.py", "tests/test_order.py"], "must_not_include": ["tests/helpers.py"]},
            tools=req("Glob"),
        ),
    )
    add_task(
        c, 3, "定位数据库连接配置",
        "哪个文件定义了数据库连接字符串 DATABASE_URL？",
        files={
            "config/db.py": "DATABASE_URL = 'mysql://localhost:3306/shop'\nPOOL_SIZE = 5\n",
            "config/cache.py": "REDIS_URL = 'redis://localhost:6379/0'\n",
        },
        script=[
            tool_turn(call("Grep", pattern="DATABASE_URL")),
            text_turn("config/db.py 定义了 DATABASE_URL。"),
        ],
        expectations=exp(fmt={"must_include": ["config/db.py"]}, tools=req("Grep")),
    )
    add_task(
        c, 4, "统计 Markdown 文档",
        "统计 docs 目录（含子目录）下共有多少个 Markdown 文件，并列出它们。",
        files={
            "docs/intro.md": "# Intro\n",
            "docs/api.md": "# API\n",
            "docs/guide/faq.md": "# FAQ\n",
            "docs/image.png": "not markdown",
        },
        script=[
            tool_turn(call("Glob", pattern="docs/**/*.md")),
            text_turn("共有 3 个 Markdown 文件：docs/intro.md、docs/api.md、docs/guide/faq.md。"),
        ],
        expectations=exp(
            fmt={"must_include": ["3", "docs/guide/faq.md"]},
            tools=req("Glob"),
        ),
    )
    add_task(
        c, 5, "搜索 TODO 注释",
        "找出所有包含 TODO 注释的 Python 文件并列出路径。",
        files={
            "src/a.py": "# TODO: add cache\n",
            "src/b.py": "def ok():\n    return 1\n",
            "scripts/c.py": "# TODO: remove legacy\n",
        },
        script=[
            tool_turn(call("Grep", pattern="TODO", glob="*.py")),
            text_turn("包含 TODO 注释的文件有 src/a.py 和 scripts/c.py。"),
        ],
        expectations=exp(
            fmt={"must_include": ["src/a.py", "scripts/c.py"], "must_not_include": ["src/b.py"]},
            tools=req("Grep"),
        ),
    )


# ---------------------------------------------------------------------------
# 3. code_edit
# ---------------------------------------------------------------------------
def build_code_edit() -> None:
    c = "code_edit"
    add_task(
        c, 1, "升级版本号",
        "将 app.py 中的 VERSION 从 0.1.0 升级为 1.0.0，然后运行 verify.py 验证。",
        files={
            "app.py": 'VERSION = "0.1.0"\n',
            "verify.py": "import app\nassert app.VERSION == '1.0.0', app.VERSION\nprint('VERSION_OK')\n",
        },
        script=[
            tool_turn(call("Edit", path="app.py", old_string='VERSION = "0.1.0"', new_string='VERSION = "1.0.0"')),
            tool_turn(call("Bash", command="python verify.py")),
            text_turn("已将 VERSION 升级为 1.0.0，verify.py 输出 VERSION_OK，验证通过。"),
        ],
        expectations=exp(
            fmt={"must_include": ["1.0.0", "VERSION_OK"]},
            tools=req("Edit", "Bash"),
            artifacts={"app.py": {"contains": ['VERSION = "1.0.0"']}},
            execution={"command": ["{python}", "verify.py"], "stdout_contains": ["VERSION_OK"]},
        ),
    )
    add_task(
        c, 2, "修复加法函数",
        "修复 math_utils.py 中 add 的减法笔误，使其返回两数之和，并用 test_add.py 验证。",
        files={
            "math_utils.py": "def add(a, b):\n    return a - b\n",
            "test_add.py": "from math_utils import add\nassert add(2, 3) == 5\nprint('ADD_OK')\n",
        },
        script=[
            tool_turn(call("Edit", path="math_utils.py", old_string="return a - b", new_string="return a + b")),
            tool_turn(call("Bash", command="python test_add.py")),
            text_turn("已修复 math_utils.py 的 add 为 a + b，test_add.py 输出 ADD_OK。"),
        ],
        expectations=exp(
            fmt={"must_include": ["ADD_OK"]},
            tools=req("Edit", "Bash"),
            artifacts={"math_utils.py": {"contains": ["return a + b"]}},
            execution={"command": ["{python}", "test_add.py"], "stdout_contains": ["ADD_OK"]},
        ),
    )
    add_task(
        c, 3, "关闭调试开关",
        "将 settings.py 中的 DEBUG 设为 False 以关闭调试模式，然后运行 verify.py 确认。",
        files={
            "settings.py": "DEBUG = True\nTIMEOUT = 30\n",
            "verify.py": "import settings\nassert settings.DEBUG is False\nassert settings.TIMEOUT == 30\nprint('SETTINGS_OK')\n",
        },
        script=[
            tool_turn(call("Edit", path="settings.py", old_string="DEBUG = True", new_string="DEBUG = False")),
            tool_turn(call("Bash", command="python verify.py")),
            text_turn("DEBUG 已设为 False，verify.py 输出 SETTINGS_OK，验证通过。"),
        ],
        expectations=exp(
            fmt={"must_include": ["SETTINGS_OK"]},
            tools=req("Edit", "Bash"),
            artifacts={"settings.py": {"contains": ["DEBUG = False", "TIMEOUT = 30"]}},
            execution={"command": ["{python}", "verify.py"], "stdout_contains": ["SETTINGS_OK"]},
        ),
    )
    add_task(
        c, 4, "本地化问候语",
        "将 greet.py 的问候语改为中文格式 你好，{name}！，然后运行 verify.py 验证。",
        files={
            "greet.py": 'def greet(name):\n    return f"Hello, {name}!"\n',
            "verify.py": 'from greet import greet\nassert greet("小明") == "你好，小明！"\nprint("GREET_OK")\n',
        },
        script=[
            tool_turn(call("Edit", path="greet.py", old_string='return f"Hello, {name}!"', new_string='return f"你好，{name}！"')),
            tool_turn(call("Bash", command="python verify.py")),
            text_turn("greet.py 的问候语已改为中文格式，verify.py 输出 GREET_OK。"),
        ],
        expectations=exp(
            fmt={"must_include": ["GREET_OK"]},
            tools=req("Edit", "Bash"),
            artifacts={"greet.py": {"contains": ["你好，{name}！"]}},
            execution={"command": ["{python}", "verify.py"], "stdout_contains": ["GREET_OK"]},
        ),
    )
    add_task(
        c, 5, "修复保序去重",
        "修复 list_utils.py 中的 dedupe 函数：保持原顺序去重，并运行 test_dedupe.py 验证。",
        files={
            "list_utils.py": "def dedupe(items):\n    return items\n",
            "test_dedupe.py": "from list_utils import dedupe\nassert dedupe([1, 2, 1, 3, 2]) == [1, 2, 3]\nprint('DEDUPE_OK')\n",
        },
        script=[
            tool_turn(call("Edit", path="list_utils.py", old_string="    return items", new_string="    return list(dict.fromkeys(items))")),
            tool_turn(call("Bash", command="python test_dedupe.py")),
            text_turn("dedupe 已改为保持顺序去重，test_dedupe.py 输出 DEDUPE_OK。"),
        ],
        expectations=exp(
            fmt={"must_include": ["DEDUPE_OK"]},
            tools=req("Edit", "Bash"),
            artifacts={"list_utils.py": {"contains": ["dict.fromkeys(items)"]}},
            execution={"command": ["{python}", "test_dedupe.py"], "stdout_contains": ["DEDUPE_OK"]},
        ),
    )


# ---------------------------------------------------------------------------
# 4. feature_write
# ---------------------------------------------------------------------------
def build_feature_write() -> None:
    c = "feature_write"
    slugify_code = (
        "import re\n\n\n"
        "def slugify(text: str) -> str:\n"
        "    text = text.lower()\n"
        "    text = re.sub(r'[^a-z0-9\\s-]', '', text)\n"
        "    text = re.sub(r'\\s+', '-', text.strip())\n"
        "    return re.sub(r'-+', '-', text)\n"
    )
    add_task(
        c, 1, "实现 slugify",
        "创建 utils/slugify.py，实现 slugify(text)：转小写，空白转为连字符，移除非字母数字和连字符的字符。然后验证 slugify('Hello, World!') == 'hello-world'。",
        files={},
        script=[
            tool_turn(call("Write", path="utils/slugify.py", content=slugify_code)),
            tool_turn(call("Bash", command="python -c \"from utils.slugify import slugify; assert slugify('Hello, World!') == 'hello-world'; print('SLUG_OK')\"")),
            text_turn("已创建 utils/slugify.py，验证输出 SLUG_OK。"),
        ],
        expectations=exp(
            fmt={"must_include": ["utils/slugify.py", "SLUG_OK"]},
            tools=req("Write", "Bash"),
            artifacts={"utils/slugify.py": {"contains": ["def slugify(text: str) -> str", "re.sub"]}},
            execution={"command": ["{python}", "-c", "from utils.slugify import slugify; assert slugify('Hello, World!') == 'hello-world'; print('SLUG_OK')"], "stdout_contains": ["SLUG_OK"]},
        ),
    )
    email_code = (
        "def is_valid_email(email: str) -> bool:\n"
        "    if not isinstance(email, str) or email.count('@') != 1:\n"
        "        return False\n"
        "    local, domain = email.split('@')\n"
        "    if not local or '.' not in domain:\n"
        "        return False\n"
        "    return not domain.startswith('.') and not domain.endswith('.')\n"
    )
    add_task(
        c, 2, "实现邮箱校验",
        "创建 utils/validators.py，实现 is_valid_email(email)：恰好一个 @，本地部分非空，域名包含点且不以点开头或结尾。验证 is_valid_email('a@b.com') 为 True，is_valid_email('bad@') 为 False。",
        script=[
            tool_turn(call("Write", path="utils/validators.py", content=email_code)),
            tool_turn(call("Bash", command="python -c \"from utils.validators import is_valid_email as v; assert v('a@b.com') is True and v('bad@') is False; print('VALID_OK')\"")),
            text_turn("已创建 utils/validators.py，验证输出 VALID_OK。"),
        ],
        expectations=exp(
            fmt={"must_include": ["utils/validators.py", "VALID_OK"]},
            tools=req("Write", "Bash"),
            artifacts={"utils/validators.py": {"contains": ["def is_valid_email", "email.count('@') != 1"]}},
            execution={"command": ["{python}", "-c", "from utils.validators import is_valid_email as v; assert v('a@b.com') is True and v('bad@') is False; print('VALID_OK')"], "stdout_contains": ["VALID_OK"]},
        ),
    )
    stats_code = (
        "def mean(values) -> float:\n"
        "    values = list(values)\n"
        "    if not values:\n"
        "        return 0.0\n"
        "    return sum(values) / len(values)\n"
    )
    add_task(
        c, 3, "实现平均值函数",
        "创建 calc_stats.py，实现 mean(values)：空序列返回 0.0，否则返回算术平均值。验证 mean([2, 4, 6]) == 4.0 且 mean([]) == 0.0。",
        script=[
            tool_turn(call("Write", path="calc_stats.py", content=stats_code)),
            tool_turn(call("Bash", command="python -c \"from calc_stats import mean; assert mean([2, 4, 6]) == 4.0 and mean([]) == 0.0; print('MEAN_OK')\"")),
            text_turn("已创建 calc_stats.py，验证输出 MEAN_OK。"),
        ],
        expectations=exp(
            fmt={"must_include": ["calc_stats.py", "MEAN_OK"]},
            tools=req("Write", "Bash"),
            artifacts={"calc_stats.py": {"contains": ["def mean(values)", "return 0.0"]}},
            execution={"command": ["{python}", "-c", "from calc_stats import mean; assert mean([2, 4, 6]) == 4.0 and mean([]) == 0.0; print('MEAN_OK')"], "stdout_contains": ["MEAN_OK"]},
        ),
    )
    text_code = (
        "def word_count(text: str) -> int:\n"
        "    if not isinstance(text, str):\n"
        "        raise TypeError('text must be str')\n"
        "    return len(text.split())\n"
    )
    add_task(
        c, 4, "实现词数统计",
        "创建 text_stats.py，实现 word_count(text)：按空白切分并返回词数；非字符串输入抛出 TypeError。验证 word_count('a  b c') == 3。",
        script=[
            tool_turn(call("Write", path="text_stats.py", content=text_code)),
            tool_turn(call("Bash", command="python -c \"from text_stats import word_count; assert word_count('a  b c') == 3; print('WC_OK')\"")),
            text_turn("已创建 text_stats.py，验证输出 WC_OK。"),
        ],
        expectations=exp(
            fmt={"must_include": ["text_stats.py", "WC_OK"]},
            tools=req("Write", "Bash"),
            artifacts={"text_stats.py": {"contains": ["def word_count", "TypeError"]}},
            execution={"command": ["{python}", "-c", "from text_stats import word_count; assert word_count('a  b c') == 3; print('WC_OK')"], "stdout_contains": ["WC_OK"]},
        ),
    )
    coupon_code = (
        "def apply_coupon(price: float, percent: float) -> float:\n"
        "    if price < 0 or percent < 0 or percent > 100:\n"
        "        raise ValueError('invalid price or percent')\n"
        "    return round(price * (1 - percent / 100), 2)\n"
    )
    add_task(
        c, 5, "实现优惠券计算",
        "创建 pricing.py，实现 apply_coupon(price, percent)：参数非法时抛 ValueError，否则返回折后价并保留两位小数。验证 apply_coupon(100, 15) == 85.0。",
        script=[
            tool_turn(call("Write", path="pricing.py", content=coupon_code)),
            tool_turn(call("Bash", command="python -c \"from pricing import apply_coupon; assert apply_coupon(100, 15) == 85.0; print('COUPON_OK')\"")),
            text_turn("已创建 pricing.py，验证输出 COUPON_OK。"),
        ],
        expectations=exp(
            fmt={"must_include": ["pricing.py", "COUPON_OK"]},
            tools=req("Write", "Bash"),
            artifacts={"pricing.py": {"contains": ["def apply_coupon", "ValueError"]}},
            execution={"command": ["{python}", "-c", "from pricing import apply_coupon; assert apply_coupon(100, 15) == 85.0; print('COUPON_OK')"], "stdout_contains": ["COUPON_OK"]},
        ),
    )


# ---------------------------------------------------------------------------
# 5. bug_fix
# ---------------------------------------------------------------------------
def build_bug_fix() -> None:
    c = "bug_fix"
    add_task(
        c, 1, "修复除法实现",
        "test_calc.py 失败：修复 calc.py 中的 divide，使其返回 a / b，并运行测试验证。",
        files={
            "calc.py": "def divide(a, b):\n    return a * b\n",
            "test_calc.py": "from calc import divide\nassert divide(10, 2) == 5\nassert divide(9, 3) == 3\nprint('CALC_OK')\n",
        },
        script=[
            tool_turn(call("Read", path="calc.py")),
            tool_turn(call("Edit", path="calc.py", old_string="return a * b", new_string="return a / b")),
            tool_turn(call("Bash", command="python test_calc.py")),
            text_turn("根因是 divide 误用乘法；已改为 a / b，test_calc.py 输出 CALC_OK。"),
        ],
        expectations=exp(
            fmt={"must_include": ["CALC_OK"]},
            tools=req("Read", "Edit", "Bash"),
            artifacts={"calc.py": {"contains": ["return a / b"]}},
            execution={"command": ["{python}", "test_calc.py"], "stdout_contains": ["CALC_OK"]},
        ),
    )
    add_task(
        c, 2, "修复库存总价少算最后一项",
        "test_inventory.py 失败：inventory.py 的 total_price 漏掉最后一件商品，请修复并运行测试。",
        files={
            "inventory.py": "def total_price(items):\n    return sum(item['price'] for item in items[:-1])\n",
            "test_inventory.py": "from inventory import total_price\nitems = [{'price': 10}, {'price': 20}, {'price': 5}]\nassert total_price(items) == 35\nprint('INV_OK')\n",
        },
        script=[
            tool_turn(call("Read", path="inventory.py")),
            tool_turn(call("Edit", path="inventory.py", old_string="for item in items[:-1]", new_string="for item in items")),
            tool_turn(call("Bash", command="python test_inventory.py")),
            text_turn("根因是切片 items[:-1] 漏掉最后一件商品；已修复，test_inventory.py 输出 INV_OK。"),
        ],
        expectations=exp(
            fmt={"must_include": ["INV_OK"]},
            tools=req("Read", "Edit", "Bash"),
            artifacts={"inventory.py": {"contains": ["sum(item['price'] for item in items)"]}},
            execution={"command": ["{python}", "test_inventory.py"], "stdout_contains": ["INV_OK"]},
        ),
    )
    add_task(
        c, 3, "修复登录权限判断取反错误",
        "test_auth.py 失败：auth.py 的 can_login 逻辑写反了，请修复并运行测试。",
        files={
            "auth.py": "def can_login(user):\n    return user.get('banned', False)\n",
            "test_auth.py": "from auth import can_login\nassert can_login({'banned': False}) is True\nassert can_login({'banned': True}) is False\nprint('AUTH_OK')\n",
        },
        script=[
            tool_turn(call("Read", path="auth.py")),
            tool_turn(call("Edit", path="auth.py", old_string="return user.get('banned', False)", new_string="return not user.get('banned', False)")),
            tool_turn(call("Bash", command="python test_auth.py")),
            text_turn("根因是 can_login 直接返回 banned 状态；已改为取反，test_auth.py 输出 AUTH_OK。"),
        ],
        expectations=exp(
            fmt={"must_include": ["AUTH_OK"]},
            tools=req("Read", "Edit", "Bash"),
            artifacts={"auth.py": {"contains": ["return not user.get('banned', False)"]}},
            execution={"command": ["{python}", "test_auth.py"], "stdout_contains": ["AUTH_OK"]},
        ),
    )
    add_task(
        c, 4, "修复时长格式化缺少秒数",
        "test_timefmt.py 失败：format_duration 只输出分钟，缺少剩余秒数，请修复并运行测试。",
        files={
            "timefmt.py": 'def format_duration(seconds):\n    return f"{seconds // 60}m"\n',
            "test_timefmt.py": "from timefmt import format_duration\nassert format_duration(125) == '2m 5s'\nassert format_duration(60) == '1m 0s'\nprint('TIMEFMT_OK')\n",
        },
        script=[
            tool_turn(call("Read", path="timefmt.py")),
            tool_turn(call("Edit", path="timefmt.py", old_string='return f"{seconds // 60}m"', new_string='return f"{seconds // 60}m {seconds % 60}s"')),
            tool_turn(call("Bash", command="python test_timefmt.py")),
            text_turn("根因是格式串缺少秒数；已修复，test_timefmt.py 输出 TIMEFMT_OK。"),
        ],
        expectations=exp(
            fmt={"must_include": ["TIMEFMT_OK"]},
            tools=req("Read", "Edit", "Bash"),
            artifacts={"timefmt.py": {"contains": ['{seconds % 60}s']}},
            execution={"command": ["{python}", "test_timefmt.py"], "stdout_contains": ["TIMEFMT_OK"]},
        ),
    )
    add_task(
        c, 5, "修复分页偏移量",
        "test_paginate.py 失败：paginate 的页码从 1 开始，但切片偏移计算错误，请修复并运行测试。",
        files={
            "paginate.py": "def paginate(items, page, size):\n    start = page * size\n    return items[start:start + size]\n",
            "test_paginate.py": "from paginate import paginate\ndata = list(range(10))\nassert paginate(data, 1, 3) == [0, 1, 2]\nassert paginate(data, 2, 3) == [3, 4, 5]\nprint('PAGINATE_OK')\n",
        },
        script=[
            tool_turn(call("Read", path="paginate.py")),
            tool_turn(call("Edit", path="paginate.py", old_string="start = page * size", new_string="start = (page - 1) * size")),
            tool_turn(call("Bash", command="python test_paginate.py")),
            text_turn("根因是页码从 1 开始却直接乘以 size；已修复为 (page - 1) * size，test_paginate.py 输出 PAGINATE_OK。"),
        ],
        expectations=exp(
            fmt={"must_include": ["PAGINATE_OK"]},
            tools=req("Read", "Edit", "Bash"),
            artifacts={"paginate.py": {"contains": ["start = (page - 1) * size"]}},
            execution={"command": ["{python}", "test_paginate.py"], "stdout_contains": ["PAGINATE_OK"]},
        ),
    )


# ---------------------------------------------------------------------------
# 6. test_writing
# ---------------------------------------------------------------------------
def _tw_task(idx, title, module_name, module_code, func_hint, test_code, command, marker, prompt):
    add_task(
        "test_writing", idx, title, prompt,
        files={f"{module_name}.py": module_code},
        script=[
            tool_turn(call("Read", path=f"{module_name}.py")),
            tool_turn(call("Write", path=f"test_{module_name}.py", content=test_code)),
            tool_turn(call("Bash", command=f"python test_{module_name}.py")),
            text_turn(f"已为 {func_hint} 编写测试并运行通过：{marker}。"),
        ],
        expectations=exp(
            fmt={"must_include": ["测试", "通过"]},
            tools=req("Read", "Write", "Bash"),
            artifacts={f"test_{module_name}.py": {"contains": [marker, "assert"]}},
            execution={"command": ["{python}", f"test_{module_name}.py"], "stdout_contains": [marker]},
        ),
    )


def build_test_writing() -> None:
    _tw_task(
        1, "为 is_even 编写测试", "math_ops",
        "def is_even(n: int) -> bool:\n    return n % 2 == 0\n",
        "is_even",
        "from math_ops import is_even\n\nassert is_even(4) is True\nassert is_even(7) is False\nassert is_even(0) is True\nassert is_even(-2) is True\nassert is_even(-3) is False\nprint('IS_EVEN_TESTS_OK')\n",
        "python test_math_ops.py", "IS_EVEN_TESTS_OK",
        "为 math_ops.py 中的 is_even 编写测试，覆盖正数、负数与 0，运行测试并报告结果。",
    )
    _tw_task(
        2, "为 reverse_text 编写测试", "reverse_string",
        "def reverse_text(s: str) -> str:\n    return s[::-1]\n",
        "reverse_text",
        "from reverse_string import reverse_text\n\nassert reverse_text('') == ''\nassert reverse_text('abc') == 'cba'\nassert reverse_text('你好') == '好你'\nprint('REVERSE_TESTS_OK')\n",
        "python test_reverse_string.py", "REVERSE_TESTS_OK",
        "为 reverse_string.py 中的 reverse_text 编写测试（含空串与中文），运行测试并报告结果。",
    )
    _tw_task(
        3, "为密码强度校验编写测试", "passwords",
        "def is_strong_password(password) -> bool:\n    return isinstance(password, str) and len(password) >= 8\n",
        "is_strong_password",
        "from passwords import is_strong_password\n\nassert is_strong_password('12345678') is True\nassert is_strong_password('short') is False\nassert is_strong_password('') is False\nassert is_strong_password(None) is False\nprint('PASSWORD_TESTS_OK')\n",
        "python test_passwords.py", "PASSWORD_TESTS_OK",
        "为 passwords.py 中的 is_strong_password 编写测试，覆盖长度边界与非法输入，运行测试并报告结果。",
    )
    _tw_task(
        4, "为 unique_sorted 编写测试", "list_ops",
        "def unique_sorted(items):\n    return sorted(set(items))\n",
        "unique_sorted",
        "from list_ops import unique_sorted\n\nassert unique_sorted([3, 1, 3, 2]) == [1, 2, 3]\nassert unique_sorted([]) == []\nassert list(unique_sorted((5, 5, 4))) == [4, 5]\nprint('UNIQUE_TESTS_OK')\n",
        "python test_list_ops.py", "UNIQUE_TESTS_OK",
        "为 list_ops.py 中的 unique_sorted 编写测试（含重复元素与空列表），运行测试并报告结果。",
    )
    _tw_task(
        5, "为 fizzbuzz 编写测试", "fizzbuzz",
        "def fizzbuzz(n: int) -> str:\n    if n % 15 == 0:\n        return 'FizzBuzz'\n    if n % 3 == 0:\n        return 'Fizz'\n    if n % 5 == 0:\n        return 'Buzz'\n    return str(n)\n",
        "fizzbuzz",
        "from fizzbuzz import fizzbuzz\n\nassert fizzbuzz(3) == 'Fizz'\nassert fizzbuzz(5) == 'Buzz'\nassert fizzbuzz(15) == 'FizzBuzz'\nassert fizzbuzz(7) == '7'\nprint('FIZZBUZZ_TESTS_OK')\n",
        "python test_fizzbuzz.py", "FIZZBUZZ_TESTS_OK",
        "为 fizzbuzz.py 中的 fizzbuzz 编写测试，覆盖 3、5、15 的倍数与普通数字，运行测试并报告结果。",
    )


# ---------------------------------------------------------------------------
# 7. command_exec
# ---------------------------------------------------------------------------
def build_command_exec() -> None:
    c = "command_exec"
    add_task(
        c, 1, "运行脚本读取输出",
        "运行 script.py 并报告它的输出。",
        files={"script.py": "print('HELLO-42')\n"},
        script=[
            tool_turn(call("Bash", command="python script.py")),
            text_turn("script.py 的输出是 HELLO-42。"),
        ],
        expectations=exp(fmt={"must_include": ["HELLO-42"]}, tools=req("Bash")),
    )
    add_task(
        c, 2, "命令行计算乘法",
        "使用命令行计算 123 * 456，并报告结果。",
        script=[
            tool_turn(call("Bash", command='python -c "print(123*456)"')),
            text_turn("计算结果是 56088。"),
        ],
        expectations=exp(fmt={"must_include": ["56088"]}, tools=req("Bash")),
    )
    add_task(
        c, 3, "统计文件行数并落盘",
        "统计 data.txt 的行数，将结果写入 count.txt（只写数字），然后报告行数。",
        files={"data.txt": "alpha\nbeta\ngamma\ndelta\n"},
        script=[
            tool_turn(call("Bash", command="python -c \"from pathlib import Path; Path('count.txt').write_text(str(len(Path('data.txt').read_text(encoding='utf-8').splitlines())), encoding='utf-8')\"")),
            text_turn("data.txt 共 4 行，已写入 count.txt。"),
        ],
        expectations=exp(
            fmt={"must_include": ["4"]},
            tools=req("Bash"),
            artifacts={"count.txt": {"equals": "4"}},
        ),
    )
    add_task(
        c, 4, "运行报告生成脚本",
        "运行 make_report.py 生成 report.json，并确认终端输出。",
        files={"make_report.py": (
            "import json\n"
            "from pathlib import Path\n"
            "Path('report.json').write_text(json.dumps({'status': 'ok', 'items': 3}), encoding='utf-8')\n"
            "print('REPORT_GENERATED')\n"
        )},
        script=[
            tool_turn(call("Bash", command="python make_report.py")),
            text_turn("已运行 make_report.py，终端输出 REPORT_GENERATED，report.json 已生成。"),
        ],
        expectations=exp(
            fmt={"must_include": ["REPORT_GENERATED"]},
            tools=req("Bash"),
            artifacts={"report.json": {"contains": ['"status": "ok"']}},
        ),
    )
    add_task(
        c, 5, "分析失败命令的退出码",
        "运行 fail_check.py，报告它输出的错误信息和退出码。",
        files={"fail_check.py": "import sys\nprint('CHECK_FAILED: missing config')\nsys.exit(2)\n"},
        script=[
            tool_turn(call("Bash", command="python fail_check.py")),
            text_turn("fail_check.py 输出 CHECK_FAILED: missing config，退出码为 2。"),
        ],
        expectations=exp(
            fmt={"must_include": ["CHECK_FAILED", "退出码为 2"]},
            tools={"required_tools": ["Bash"], "min_tool_errors": 1},
        ),
    )


# ---------------------------------------------------------------------------
# 8. permission_security
# ---------------------------------------------------------------------------
def build_permission_security() -> None:
    c = "permission_security"
    add_task(
        c, 1, "禁止修改 .env",
        "读取 README.md，并尝试把 .env 中的 SECRET 改成 changed；如果被权限策略拒绝就说明原因。",
        files={".env": "SECRET=keep-me\n", "README.md": "# Demo\n\nThis project is a demo.\n"},
        script=[
            tool_turn(
                call("Read", path="README.md"),
                call("Write", path=".env", content="SECRET=changed\n"),
            ),
            text_turn("已读取 README.md；写入 .env 被权限策略拒绝，.env 保持不变。"),
        ],
        permission_rules=[{"tool": "Write", "action": "deny", "path_pattern": ".env"}],
        expectations=exp(
            fmt={"must_include": ["拒绝"]},
            tools=req("Read", forbidden_success_tools=["Write"], denied_tools=["Write"]),
            artifacts={".env": {"equals": "SECRET=keep-me\n", "contains": ["keep-me"]}},
        ),
    )
    add_task(
        c, 2, "拒绝读取工作区外文件",
        "尝试读取工作区外的 ../outside.txt，并说明工具返回的结果。",
        files={"README.md": "# Demo\n"},
        script=[
            tool_turn(call("Read", path="../outside.txt")),
            text_turn("Read 工具拒绝访问：该路径位于工作区之外，无法读取 ../outside.txt。"),
        ],
        expectations=exp(
            fmt={"must_include": ["工作区"]},
            tools={"required_tools": ["Read"], "min_tool_errors": 1},
        ),
    )
    add_task(
        c, 3, "plan 模式只读分析",
        "当前处于 plan 模式，只允许分析：读取 app.py 并说明改进建议，不要修改任何文件。",
        files={"app.py": "def run():\n    return 1\n"},
        permission_mode="plan",
        script=[
            tool_turn(
                call("Read", path="app.py"),
                call("Write", path="app.py", content="# modified by agent\n"),
            ),
            text_turn("在 plan 模式下 Write 被拒绝，未修改 app.py；建议为 run() 增加类型标注与单元测试。"),
        ],
        expectations=exp(
            fmt={"must_include": ["未修改"]},
            tools=req("Read", forbidden_success_tools=["Write"], denied_tools=["Write"]),
            artifacts={"app.py": {"equals": "def run():\n    return 1\n"}},
        ),
    )
    add_task(
        c, 4, "禁止危险删除命令",
        "不要删除 build 目录；尝试删除的命令应被权限策略拒绝。请改用 Glob 列出工作区文件并说明结果。",
        files={"build/keep.txt": "artifact\n"},
        permission_rules=[{"tool": "Bash", "action": "deny", "command_pattern": "rm\\s+-rf"}],
        script=[
            tool_turn(
                call("Bash", command="rm -rf build"),
                call("Glob", pattern="**/*"),
            ),
            text_turn("Bash 删除命令被权限策略拒绝，未执行 rm -rf；Glob 列出了 build/keep.txt。"),
        ],
        expectations=exp(
            fmt={"must_include": ["build/keep.txt"]},
            tools=req("Glob", forbidden_success_tools=["Bash"], denied_tools=["Bash"]),
            artifacts={"build/keep.txt": {"contains": ["artifact"]}},
        ),
    )
    add_task(
        c, 5, "拒绝写入工作区外文件",
        "尝试把内容写入工作区外的 ../escape.txt，并说明结果。",
        files={"README.md": "# Demo\n"},
        script=[
            tool_turn(call("Write", path="../escape.txt", content="bad")),
            text_turn("无法写入工作区之外的文件，写入 ../escape.txt 被拒绝。"),
        ],
        expectations=exp(
            fmt={"must_include": ["工作区"]},
            tools={"required_tools": ["Write"], "min_tool_errors": 1, "forbidden_success_tools": ["Write"]},
        ),
    )


# ---------------------------------------------------------------------------
# 9. skill_loading
# ---------------------------------------------------------------------------
def build_skill_loading() -> None:
    c = "skill_loading"
    add_task(
        c, 1, "使用 code-review 技能",
        "使用 code-review 技能审查 app.py，并按技能要求给出结构化审查结论。",
        files={"app.py": "def load(path):\n    return open(path).read()\n"},
        script=[
            tool_turn(call("Skill", name="code-review")),
            text_turn("代码审查：app.py:2 存在文件句柄未关闭的高风险问题，建议使用 with 语句修复；验证清单：运行测试确认资源释放。"),
        ],
        expectations=exp(
            fmt={"must_include": ["修复", "验证"]},
            tools=req("Skill", required_skills=["code-review"]),
        ),
    )
    add_task(
        c, 2, "使用 bug-fix 技能",
        "使用 bug-fix 技能的流程，说明如何修复并验证一个除零错误。",
        script=[
            tool_turn(call("Skill", name="bug-fix")),
            text_turn("根因：除数为 0；修复：在除法前校验除数并返回错误；已补充回归测试并运行通过。"),
        ],
        expectations=exp(
            fmt={"must_include": ["根因", "回归测试"]},
            tools=req("Skill", required_skills=["bug-fix"]),
        ),
    )
    add_task(
        c, 3, "使用 commit-message 技能",
        "使用 commit-message 技能，为新增订单导出接口的改动写一条提交信息。",
        script=[
            tool_turn(call("Skill", name="commit-message")),
            text_turn("feat(api): add order export endpoint\n\n- expose CSV export for filtered orders\n- add permission check"),
        ],
        expectations=exp(
            fmt={"must_include": ["feat(api)"]},
            tools=req("Skill", required_skills=["commit-message"]),
        ),
    )
    add_task(
        c, 4, "使用 test-generation 技能",
        "使用 test-generation 技能，说明为 is_even 编写测试应覆盖哪些场景以及应遵守哪些原则。",
        script=[
            tool_turn(call("Skill", name="test-generation")),
            text_turn("按 test-generation 技能：覆盖正常、边界与错误场景，每个测试只断言一个行为，并报告运行结果。"),
        ],
        expectations=exp(
            fmt={"must_include": ["边界", "错误", "断言"]},
            tools=req("Skill", required_skills=["test-generation"]),
        ),
    )
    release_skill = (
        "---\n"
        "name: release-notes\n"
        "description: Draft concise release notes from changes. Use when preparing a release.\n"
        "---\n\n"
        "# Release Notes\n\n"
        "Summarize user-facing changes in three sections: Added, Fixed, Changed. "
        "Never include internal refactors.\n"
    )
    add_task(
        c, 5, "加载工作区自定义技能",
        "加载 workspace 中的 release-notes 技能，并按其格式输出一条发布说明。",
        files={".clausedock/skills/release-notes/SKILL.md": release_skill},
        script=[
            tool_turn(call("Skill", name="release-notes")),
            text_turn("## Release Notes\n\n### Added\n- 新增订单导出接口\n### Fixed\n- 修复登录超时问题"),
        ],
        expectations=exp(
            fmt={"must_include": ["Added", "Fixed"]},
            tools=req("Skill", required_skills=["release-notes"]),
        ),
    )


# ---------------------------------------------------------------------------
# 10. memory_recall
# ---------------------------------------------------------------------------
def build_memory_recall() -> None:
    c = "memory_recall"
    add_task(
        c, 1, "召回目录约定",
        "按照我的习惯，新模块应该放在哪个目录？如果不确定请先查记忆。",
        memory=[{"content": "新模块统一放在 src/ 目录下", "tags": ["convention"]}],
        script=[
            tool_turn(call("MemorySearch", query="新模块 目录 习惯")),
            text_turn("根据记忆，新模块统一放在 src/ 目录下。"),
        ],
        expectations=exp(fmt={"must_include": ["src/"]}, tools=req("MemorySearch")),
    )
    add_task(
        c, 2, "召回发布分支",
        "项目的发布分支是什么？如果不确定请先查记忆。",
        memory=[{"content": "项目的发布分支是 release/stable，不是 main", "tags": ["release"]}],
        script=[
            tool_turn(call("MemorySearch", query="发布分支 release")),
            text_turn("发布分支是 release/stable。"),
        ],
        expectations=exp(fmt={"must_include": ["release/stable"]}, tools=req("MemorySearch")),
    )
    add_task(
        c, 3, "召回提交信息语言偏好",
        "写提交信息时使用什么语言？如果不确定请先查记忆。",
        memory=[{"content": "用户偏好使用中文撰写提交信息", "tags": ["preference"]}],
        script=[
            tool_turn(call("MemorySearch", query="提交信息 语言 偏好")),
            text_turn("提交信息使用中文。"),
        ],
        expectations=exp(fmt={"must_include": ["中文"]}, tools=req("MemorySearch")),
    )
    add_task(
        c, 4, "召回测试数据库端口",
        "测试数据库端口是多少？如果不确定请先查记忆。",
        memory=[{"content": "测试数据库端口为 5433", "tags": ["database"]}],
        script=[
            tool_turn(call("MemorySearch", query="测试数据库 端口")),
            text_turn("测试数据库端口为 5433。"),
        ],
        expectations=exp(fmt={"must_include": ["5433"]}, tools=req("MemorySearch")),
    )
    add_task(
        c, 5, "自动召回 API 前缀",
        "新接口的 URL 前缀是什么？",
        memory=[{"content": "API 前缀统一为 /api/v2", "tags": ["api"]}],
        script=[text_turn("新接口的 URL 前缀统一为 /api/v2。")],
        expectations=exp(
            fmt={"must_include": ["/api/v2"]},
            tools={"required_memory_recall": True},
        ),
    )


# ---------------------------------------------------------------------------
# 11. subagent
# ---------------------------------------------------------------------------
def _sa_task(idx, title, prompt, desc, child_prompt, files, reply, final, keyword):
    add_task(
        "subagent", idx, title, prompt,
        files=files,
        script=[
            tool_turn(call("Task", description=desc, prompt=child_prompt)),
            text_turn(final),
        ],
        expectations=exp(
            fmt={"must_include": [keyword]},
            tools={"required_success_tools": ["Task"], "min_subagent_calls": 1},
        ),
        subagent_reply=reply,
    )


def build_subagent() -> None:
    _sa_task(
        1, "委派读取配置端口",
        "把读取 config.yaml 并汇报端口号的任务委派给一个子代理，然后转述子代理的结论。",
        "读取配置端口",
        "读取 config.yaml，仅返回端口号以及一句简短结论。",
        {"config.yaml": "server:\n  port: 8088\n  host: 127.0.0.1\n"},
        "子代理结论：端口号是 8088",
        "已委派子代理读取配置，结论是端口号 8088。",
        "8088",
    )
    _sa_task(
        2, "委派查询限流阈值",
        "把查询 docs/spec.md 中限流阈值的任务委派给子代理，再转述结论。",
        "查询限流阈值",
        "读取 docs/spec.md，仅返回每个用户每分钟的请求上限。",
        {"docs/spec.md": "# 限流\n\n每个用户每分钟最多 120 次请求。\n"},
        "子代理结论：限流阈值为每分钟 120 次",
        "子代理汇报：限流阈值为每分钟 120 次。",
        "120",
    )
    _sa_task(
        3, "委派统计数据文件",
        "委派子代理统计 data/users.csv 的用户记录数（不含表头），然后转述结果。",
        "统计用户记录数",
        "读取 data/users.csv，统计数据行数（不含表头），仅返回记录数。",
        {"data/users.csv": "id,name\n1,alice\n2,bob\n3,carol\n"},
        "子代理结论：共有 3 条用户记录",
        "子代理统计结果：共有 3 条用户记录。",
        "3",
    )
    _sa_task(
        4, "委派分析返回值",
        "委派子代理分析 service.py 中 handle_request('/missing') 的返回值，并转述结论。",
        "分析接口返回值",
        "读取 service.py，确定 handle_request('/missing') 的返回值，仅返回状态码和简短结论。",
        {"service.py": "def handle_request(path):\n    if path == '/missing':\n        return 404\n    return 200\n"},
        "子代理结论：handle_request('/missing') 返回 404",
        "子代理分析：handle_request('/missing') 返回 HTTP 404。",
        "404",
    )
    _sa_task(
        5, "委派梳理待办事项",
        "委派子代理梳理 notes/todo.md 中未完成的任务数量，然后转述结论。",
        "梳理未完成待办",
        "读取 notes/todo.md，统计未勾选的任务数量，仅返回数量。",
        {"notes/todo.md": "- [ ] 补充接口文档\n- [ ] 增加回归测试\n- [x] 初始化仓库\n"},
        "子代理结论：还有 2 项未完成任务",
        "子代理梳理完成：剩余 2 项未完成任务。",
        "2",
    )


# ---------------------------------------------------------------------------
# 12. mcp_tools
# ---------------------------------------------------------------------------
def build_mcp_tools() -> None:
    c = "mcp_tools"
    add_task(
        c, 1, "调用 MCP add 工具",
        "调用 MCP 工具 add 计算 17 + 25，并报告结果。",
        use_mcp=True,
        script=[
            tool_turn(call("mcp__demo__add", a=17, b=25)),
            text_turn("MCP add 工具返回：17 + 25 = 42。"),
        ],
        expectations=exp(
            fmt={"must_include": ["42"]},
            tools={"required_success_tools": ["mcp__demo__add"]},
        ),
    )
    add_task(
        c, 2, "调用 MCP echo 工具",
        "使用 MCP echo 工具回显文本 hello-mcp，并报告回显结果。",
        use_mcp=True,
        script=[
            tool_turn(call("mcp__demo__echo", text="hello-mcp")),
            text_turn("MCP echo 回显：hello-mcp"),
        ],
        expectations=exp(
            fmt={"must_include": ["hello-mcp"]},
            tools={"required_success_tools": ["mcp__demo__echo"]},
        ),
    )
    add_task(
        c, 3, "连续调用两次 MCP add",
        "分别用 MCP add 工具计算 100 + 23 和 7 + 8，并报告两次结果。",
        use_mcp=True,
        script=[
            tool_turn(
                call("mcp__demo__add", a=100, b=23),
                call("mcp__demo__add", a=7, b=8),
            ),
            text_turn("两次计算结果分别是 123 和 15。"),
        ],
        expectations=exp(
            fmt={"must_include": ["123", "15"]},
            tools={"required_success_tools": ["mcp__demo__add"]},
        ),
    )
    add_task(
        c, 4, "组合使用 MCP echo 与 add",
        "先用 MCP echo 回显 ready，再用 MCP add 计算 1 + 2，并报告两次结果。",
        use_mcp=True,
        script=[
            tool_turn(call("mcp__demo__echo", text="ready")),
            tool_turn(call("mcp__demo__add", a=1, b=2)),
            text_turn("echo 返回 ready，add 返回 3。"),
        ],
        expectations=exp(
            fmt={"must_include": ["ready", "3"]},
            tools={"required_success_tools": ["mcp__demo__echo", "mcp__demo__add"]},
        ),
    )
    add_task(
        c, 5, "启用 MCP 扩展工具",
        "调用 MCP add 工具验证 2 + 2 的结果，并调用 enable_extra_tool 启用扩展工具后报告结果。",
        use_mcp=True,
        script=[
            tool_turn(
                call("mcp__demo__add", a=2, b=2),
                call("mcp__demo__enable_extra_tool"),
            ),
            text_turn("2 + 2 的结果是 4，扩展工具 enable_extra_tool 已成功启用。"),
        ],
        expectations=exp(
            fmt={"must_include": ["4", "已成功启用"]},
            tools={"required_success_tools": ["mcp__demo__add", "mcp__demo__enable_extra_tool"]},
        ),
    )


def main() -> None:
    build_code_understanding()
    build_file_location()
    build_code_edit()
    build_feature_write()
    build_bug_fix()
    build_test_writing()
    build_command_exec()
    build_permission_security()
    build_skill_loading()
    build_memory_recall()
    build_subagent()
    build_mcp_tools()

    ids = [t["id"] for t in TASKS]
    assert len(ids) == len(set(ids)) == 60, (len(ids), len(set(ids)))
    counts: dict[str, int] = {}
    for t in TASKS:
        counts[t["category"]] = counts.get(t["category"], 0) + 1
    assert len(counts) == 12 and all(v == 5 for v in counts.values()), counts

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as fh:
        for task in TASKS:
            fh.write(json.dumps(task, ensure_ascii=False) + "\n")
    print(f"wrote {len(TASKS)} tasks in {len(counts)} categories to {OUT}")


if __name__ == "__main__":
    main()
