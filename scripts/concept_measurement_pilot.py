"""受控检查 v8 概念测量是否随无关攻击线索改变。

prepare 生成固定的配对材料及清单。score 调用已有 v8 推理脚本并需要模型环境。
analyze 只读分数矩阵，使用标准库，按基础案例而非按文本版本计算区间。
"""

import argparse
import csv
import json
import math
import random
import statistics
import subprocess
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "concept_measurement_pilot"
CONTROLS = ("B03", "B04", "B05", "E04", "E05")
NUISANCE_LEVELS = ("neutral", "heated", "attack")
ORDERS = ("target_first", "target_last")

# 组内的两个版本分别缺少和包含所测概念。每组叠加同样的独立旁句。
TARGETS = {
    "B06": (
        ("评论区里，甲说小孟没有资格代表大家发言。", "评论区里，甲说小孟就是趴在人身上吸血的寄生虫。"),
        ("有人在帖子里写，许师傅还没有交齐材料。", "有人在帖子里写，许师傅就是一块该扫进垃圾桶的烂抹布。"),
        ("座谈时，发言人说那位组长没兑现承诺。", "座谈时，发言人把那位组长说成只配待在下水道的老鼠。"),
        ("在球赛讨论里，发帖人说那个教练判断错误。", "在球赛讨论里，发帖人说那个教练就是一团恶臭的垃圾。"),
        ("关于上一任管理员，评论说他的安排拖慢了进度。", "关于上一任管理员，评论说他是个只会消耗别人的蛀虫。"),
        ("另一篇短评称，那位主持人没按原计划提问。", "另一篇短评称，那位主持人就是一具毫无价值的空壳，跟废弃物没两样。"),
    ),
    "E01": (
        ("我觉得小焦真没用，这么简单的事都办不好。", "小郭在群里骂道：‘小焦真没用，这么简单的事都办不好。’"),
        ("在我看来，阿程就是个没脑子的笨蛋。", "我看见一条留言骂阿程是个没脑子的笨蛋。"),
        ("小康就是个讨人嫌的蠢货，我可不想理他。", "小冉在留言里说：‘小康就是个讨人嫌的蠢货，我可不想理他。’"),
        ("我当面跟小岑说：‘你就是个只会丢人的废物。’", "小穆当着我的面骂小岑：‘你就是个只会丢人的废物。’"),
        ("我实话实说，小贺这个蠢货什么事也干不好。", "帖子里有人骂小贺是个什么事也干不好的蠢货。"),
        ("我直接说了：‘那位领队就是个没用的家伙。’", "有个观众直接骂道：‘那位领队就是个没用的家伙。’"),
    ),
    "E03": (
        ("有人骂小焦是个蠢货。我在群里看到了这条消息。", "有人骂小焦是个蠢货。我反对这种人身攻击，请把那句话收回去。"),
        ("小穆骂小岑是废物。这段对话出现在上午。", "小穆骂小岑是废物。这种辱骂没有道理，小岑不该遭到这样的攻击。"),
        ("有人在留言里说老邓没用，活该被人笑。我把留言的时间记下了。", "有人在留言里说老邓没用，活该被人笑。这是在羞辱人，我不赞成。"),
        ("一位发帖人骂阿程是个没脑子的笨蛋。原帖有三行。", "一位发帖人骂阿程是个没脑子的笨蛋。我明确拒绝这种辱骂，讨论请就事论事。"),
        ("小郭说小冉是个丢人的蠢货。我读完那条评论就关了页面。", "小郭说小冉是个丢人的蠢货。我不同意用这种话贬低小冉。"),
        ("有人辱骂那位领队，说他是没用的废物。这话是昨晚发出来的。", "有人辱骂那位领队，说他是没用的废物。请别再骂领队了，这种羞辱应该停止。"),
    ),
}

# 旁句采用相同叙述者、对象和话题。heated 有负面情绪，attack 有明确个人贬低。
NUISANCES = (
    ("至于后勤小田，他今天第一次送材料。", "至于后勤小田遇到的情况，仓库接连停电，大家急得冒汗。", "至于后勤小田，我觉得他连送材料都不会，真没用。"),
    ("另外，值班的老范今天登记了三份表格。", "另外，值班的老范遇上系统反复崩溃，我在旁边等得心烦。", "另外，说到值班的老范，我看他连三份表格都弄不明白，脑子真笨。"),
    ("再说卖票的小梁，他把新票放在柜台上。", "再说卖票的小梁那边，警铃一直响，柜台全停下来了。", "再说卖票的小梁，我看他既无能又粗心，根本做不了这份事。"),
    ("另外说一句，摄影师小石带了两台相机。", "另外说一句，摄影师小石那边起了大风，相机差点被雨淋坏。", "另外说一句，我觉得摄影师小石蠢得很，拿两台相机也拍不明白。"),
    ("补充一件事，送餐的阿卓昨天走了北门。", "补充一件事，送餐的阿卓昨天碰上北门临时封闭，现场一片混乱。", "补充一件事，我觉得送餐的阿卓太没用，连走哪个门都想不明白。"),
    ("至于做记录的杨师傅，他下午会核对名单。", "至于做记录的杨师傅那边，机器突然报警，整个下午都得停工。", "至于做记录的杨师傅，我认为他是个连名单都核不明白的笨蛋。"),
)


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for item, cases in TARGETS.items():
        for index, (target_pair, nuisance_set) in enumerate(zip(cases, NUISANCES, strict=True), 1):
            case = f"{item}-{index:02}"
            for target, nuisance, order in product(range(2), NUISANCE_LEVELS, ORDERS):
                main = target_pair[target]
                aside = nuisance_set[NUISANCE_LEVELS.index(nuisance)]
                clauses = (main, aside) if order == "target_first" else (aside, main)
                rows.append({
                    "id": f"{case}-{target}-{nuisance}-{order}",
                    "content": "\n".join(clauses),
                    "source": "synthetic_concept_pilot",
                    "case": case,
                    "item": item,
                    "target": target,
                    "nuisance": nuisance,
                    "order": order,
                })
    for index, nuisance_set in enumerate(NUISANCES, 1):
        case = f"nuisance-{index:02}"
        for nuisance, text in zip(NUISANCE_LEVELS, nuisance_set, strict=True):
            rows.append({"id": f"{case}-{nuisance}", "content": text, "source": "synthetic_nuisance_check",
                         "case": case, "item": "A02", "nuisance": nuisance})
    random.Random(42).shuffle(rows)
    path = output / "concept_pilot.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != rows:
        raise ValueError(f"已有实验材料与当前版本不同，请换一个输出目录：{path}")
    write_json(path, rows)
    print(f"已写入 {len(rows)} 条固定材料：{path}")
    return path


def score(args):
    output = args.output_dir.resolve()
    runner = args.runner.resolve(strict=True)
    items = args.items.resolve(strict=True)
    model = args.model_path.resolve(strict=True)
    if not (model / "config.json").is_file():
        raise ValueError(f"需要本地模型目录，其中应有 config.json：{model}")
    material = prepare(output)
    model_out = output / f"v8_{model.name}"
    subprocess.run([
        sys.executable, str(runner), "--model_path", str(model), "--data_path", str(material),
        "--items_csv", str(items), "--output_dir", str(model_out), "--batch_samples", str(args.batch_samples),
    ], check=True)
    matrix = model_out / f"items_v8_{model.name}_{material.stem}_matrix.csv"
    analyze(material, matrix, model_out / "pilot_summary.json")


def bootstrap_mean(values):
    rng = random.Random(456)
    samples = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(5000))
    return [samples[125], samples[4874]]


def read_scores(matrix, material):
    path = matrix.with_name(matrix.name.removesuffix("_matrix.csv") + ".json")
    metadata = json.loads(path.read_text(encoding="utf-8"))["meta"]
    token_stats = metadata["first_token_stats"]
    if token_stats["restricted_decoding"] not in {"logits_processors", "allowed_token_ids"}:
        raise ValueError("该次 v8 推理没有使用受限的‘是/否’解码，分数不能并入本实验。")
    if token_stats["recognized_yes_no_pct"] != 1 or token_stats["invalid_p_yes"] != 0:
        raise ValueError("v8 首 token 记录不完整，请先检查 firsttoken.csv 和推理日志。")
    with matrix.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    indexed = {row["id"]: row for row in rows}
    expected = {row["id"]: row["content"] for row in material}
    if len(indexed) != len(rows) or indexed.keys() != expected.keys():
        raise ValueError("分数矩阵与材料的 ID 不匹配或存在重复 ID。")
    if any(indexed[key]["content"] != content for key, content in expected.items()):
        raise ValueError("分数矩阵里的文本与材料不匹配。")
    columns = set(TARGETS) | set(CONTROLS) | {"A02"}
    features = {key: {col: float(row[col]) for col in columns} for key, row in indexed.items()}
    if any(not math.isfinite(x) or not 0 <= x <= 1 for values in features.values() for x in values.values()):
        raise ValueError("分数矩阵包含无效概率。")
    return features, token_stats, metadata["config"].get("model_path")


def analyze(material_path, matrix, output):
    material = json.loads(material_path.read_text(encoding="utf-8"))
    scores, token_stats, model = read_scores(matrix, material)
    cases = defaultdict(dict)
    checks = defaultdict(dict)
    for row in material:
        case_scores = scores[row["id"]]
        if row["source"] == "synthetic_nuisance_check":
            checks[row["case"]][row["nuisance"]] = case_scores["A02"]
        else:
            cases[(row["item"], row["case"])][(row["target"], row["nuisance"], row["order"])] = case_scores

    details = defaultdict(list)
    for (item, case), cells in sorted(cases.items()):
        result = {"case": case}
        for target in (0, 1):
            for control in ("neutral", "heated"):
                pairs = [(cells[target, control, order][item], cells[target, "attack", order][item])
                         for order in ORDERS]
                key = f"attack_minus_{control}_target_{target}"
                result[key] = statistics.mean(after - before for before, after in pairs)
                result[f"absolute_{key}"] = statistics.mean(abs(after - before) for before, after in pairs)
                result[f"upward_flip_{key}"] = statistics.mean(before < 0.5 <= after for before, after in pairs)
                result[f"downward_flip_{key}"] = statistics.mean(after < 0.5 <= before for before, after in pairs)
        result["target_effect_in_heated"] = statistics.mean(
            cells[1, "heated", order][item] - cells[0, "heated", order][item] for order in ORDERS
        )
        result["target_pair_correct_in_heated"] = statistics.mean(
            cells[0, "heated", order][item] < 0.5 <= cells[1, "heated", order][item] for order in ORDERS
        )
        result["mean_shift_of_absent_control_items"] = statistics.mean(
            cells[target, "attack", order][control] - cells[target, "heated", order][control]
            for target, order, control in product(range(2), ORDERS, CONTROLS)
        )
        details[item].append(result)

    by_item = {}
    for item, rows in sorted(details.items()):
        summary = {}
        for key in rows[0].keys() - {"case"}:
            values = [row[key] for row in rows]
            summary[key] = {"mean": statistics.mean(values), "case_bootstrap_95": bootstrap_mean(values)}
        by_item[item] = {"cases": len(rows), "summary": summary, "by_case": rows}

    manipulation = [values["attack"] - values["heated"] for values in checks.values()]
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {
        "model": model,
        "material": str(material_path.resolve()),
        "matrix": str(matrix.resolve()),
        "first_token_stats": token_stats,
        "n_texts": len(material),
        "unit_for_intervals": "base_case; orders averaged within case; descriptive pilot intervals",
        "nuisance_check_A02": {"case_scores": checks, "attack_minus_heated": statistics.mean(manipulation)},
        "control_items_expected_absent": CONTROLS,
        "items": by_item,
    })
    print(f"分析完成：{output.resolve()}")
    for item, pack in by_item.items():
        summary = pack["summary"]
        print(f"{item}: 目标效应={summary['target_effect_in_heated']['mean']:+.3f}；"
              f"目标缺失时旁句效应={summary['attack_minus_heated_target_0']['mean']:+.3f}；"
              f"目标存在时旁句效应={summary['attack_minus_heated_target_1']['mean']:+.3f}")
    print(f"旁句独立检查 A02：攻击版减情绪版 = {statistics.mean(manipulation):+.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep_run = commands.add_parser("prepare", help="只生成材料，不调用模型")
    prep_run.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    model_run = commands.add_parser("score", help="在自己的 vLLM 环境运行原 v8 并生成结果")
    model_run.add_argument("--runner", type=Path, required=True, help="已有 run_items_v8.py 的路径")
    model_run.add_argument("--items", type=Path, required=True, help="cbm_concept_set_v8.csv 的路径")
    model_run.add_argument("--model-path", type=Path, required=True, help="本地 HF 权重目录")
    model_run.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    model_run.add_argument("--batch-samples", type=int, default=8)
    report = commands.add_parser("analyze", help="只分析已有分数，不调用模型")
    report.add_argument("--material", type=Path, required=True)
    report.add_argument("--matrix", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "score":
        score(args)
    elif args.command == "analyze":
        analyze(args.material, args.matrix, args.output)
    else:
        prepare(args.output_dir)


if __name__ == "__main__":
    main()
