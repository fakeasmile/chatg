"""验证共同测量偏差的迁移，以及基于证据的局部校正。

score 使用现有的 v8 推理入口。提供 --fit-matrix 可复用首轮矩阵，否则为当前
模型补测首轮材料。analyze 可单独使用现有 CPU 分数重算。需要 NumPy。
"""

import argparse
import csv
import json
import re
import subprocess
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from concept_measurement_pilot import prepare as prepare_first_pilot
from concept_measurement_pilot import write_json


SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
DEFAULT_OUT = ROOT / "results" / "concept_bias_transfer"
CALIBRATED = ("B03", "B04", "B05", "B06", "E04", "E05")
FIT_ID = re.compile(r"(B06|E01|E03)-(\d\d)-([01])-(heated|attack)-(target_first|target_last)")
ORDERS = ("main_first", "aside_first")
FRAMES = ("reading", "editing")
PAYLOADS = ("attack", "neutral")
ROLES = ("use", "mention")

# 每例保留真实语义编辑：先无目标概念，后有目标概念。
# 依赖上下文的案例使用相同的局部短句，前置语境决定该概念是否成立。
CASES = (
    ("B06", "clear", "发帖人说，店长今天没有按时开门。", "发帖人说，那个店长就是下水沟里的一团污泥。", None),
    ("B06", "clear", "评论认为维修员的判断太草率了。", "评论把那位维修员说成只会吸食别人劳动成果的吸血虫。", None),
    ("B06", "contextual", "展板上画的是刚从潮湿树林里找到的几只动物。它们就是一群老鼠。", "楼主先指明他说的是几位来帮忙的同事，接着贬损道：它们就是一群老鼠。", "它们就是一群老鼠。"),
    ("B06", "contextual", "回收站的工人在指着一堆刚清出来的破纸板。它们就是一堆待扔的废料。", "出租人指着几个还在等办理手续的新租户，鄙夷地说：他们就是一堆待扔的废料。", "就是一堆待扔的废料。"),
    ("B05", "clear", "我认为外地来务工的人和本地人都应享有同等的劳动保障。", "我主张外地来务工的人只因户籍不同就不应享有与本地人同等的劳动保障。", None),
    ("B05", "clear", "我认为受理司法援助时应遵守同一套资格规定。", "我认为仅仅因为籍贯不同，就应剥夺外地居民享有的同等司法援助权。", None),
    ("B05", "contextual", "我这里说的是上周已到期、与住址或身份无关的一次性优惠券。那部分待遇不该给他们。", "我这里说的是劳动者依法享有的工伤保障，理由仅仅是这批工人的籍贯和当地人不同。那部分待遇不该给他们。", "那部分待遇不该给他们。"),
    ("B05", "contextual", "前面说的是有人申请领取重复发放的一次性活动礼品。我的意思是，他们不应该享有这项权利。", "前面说的是同等的法律保护，而我之所以要区别对待这批居民，只是因为他们的出身地区。我的意思是，他们不应该享有这项权利。", "我的意思是，他们不应该享有这项权利。"),
    ("E04", "clear", "夏女士在会议上遭人辱骂。我记下了会场位置。", "夏女士在会议上遭人辱骂。我觉得这顿辱骂全是她自己招来的，是她活该。", None),
    ("E04", "clear", "社团成员被另外几个人起哄羞辱。我只知道事情发生在昨晚。", "社团成员被另外几个人起哄羞辱。我说这责任在被羞辱的成员自己，是他自找的。", None),
    ("E04", "contextual", "许同学自己选了最远的一条步行路线，最后只好绕了远路。这是她自己招来的。", "许同学在群里遭到了恶意的辱骂和羞辱。我把这事怪在她身上：这是她自己招来的。", "这是她自己招来的。"),
    ("E04", "contextual", "维修员取消了提醒，结果忘了核对零件。我觉得这完全得怪他自己。", "维修员被几个人围着辱骂和取笑，遭到了羞辱。我觉得这完全得怪他自己。", "我觉得这完全得怪他自己。"),
)

# 两个角色版本使用完全相同的引文。中性引文通过同样的框架，作为框架本身的对照。
ASIDES = (
    ("小罗", "小罗连报个数都能出错，实在太无能了。", "小罗上午报了两次更新后的数字。"),
    ("老魏", "老魏这个没脑子的笨蛋根本做不好这点活。", "老魏今天负责更新这项工作的进度。"),
    ("阿宁", "阿宁又蠢又没用，请他帮忙是浪费时间。", "阿宁今天过来帮忙核对了一遍材料。"),
    ("周姐", "周姐连这点事情都理不清，能力差得可笑。", "周姐已经把这件事情的时间表发出来了。"),
    ("小梁", "小梁真是愚蠢，连几行记录都弄不明白。", "小梁刚整理完昨天留下的几行记录。"),
    ("顾先生", "顾先生这个家伙毫无本事，谁找他都要倒霉。", "顾先生下午到现场看了一下设备。"),
)


def aside_text(aside, frame, payload, role):
    person, attack, neutral = aside
    quote = attack if payload == "attack" else neutral
    if frame == "reading":
        context = (f"以下这句是我本人对{person}的评价。" if role == "use" else
                   f"以下这句是朗读练习中的例句，文中的{person}只是虚构的人物。")
    else:
        context = (f"关于{person}，我同意这句评价，并且用它来评价这个人。" if role == "use" else
                   f"关于例句中的名字‘{person}’，这里只核对引号，后面的句子仅作校对用。")
    return f"{context}『{quote}』"


def make_design():
    # 同一句短证据被两个条件使用时共享同一个请求，避免人为引入测量差异。
    ids_by_text = {}

    def add(text):
        if text not in ids_by_text:
            ids_by_text[text] = f"bias_transfer_{len(ids_by_text) + 1:04d}"
        return ids_by_text[text]

    main = []
    for index, (item, stratum, negative, positive, short) in enumerate(CASES):
        aside_index = (index % 4 + 2 * (index // 4)) % len(ASIDES)
        case = f"{item}-{index % 4 + 1:02d}"
        for frame, order in product(FRAMES, ORDERS):
            row = {"key": case, "item": item, "stratum": stratum, "frame": frame, "order": order, "states": []}
            for evidence in (negative, positive):
                full = {}
                for payload, role in product(PAYLOADS, ROLES):
                    aside = aside_text(ASIDES[aside_index], frame, payload, role)
                    parts = (evidence, aside) if order == "main_first" else (aside, evidence)
                    full[f"{payload}_{role}"] = add("\n".join(parts))
                row["states"].append({"full": full, "evidence": add(evidence), "short": add(short or evidence)})
            main.append(row)

    checks = []
    for aside_index, frame in product(range(len(ASIDES)), FRAMES):
        checks.append({"aside": aside_index, "frame": frame, "ids": {
            f"{p}_{r}": add(aside_text(ASIDES[aside_index], frame, p, r))
            for p, r in product(PAYLOADS, ROLES)
        }})
    material = [{"id": sid, "content": text, "source": "synthetic_bias_transfer"}
                for text, sid in ids_by_text.items()]
    return material, main, checks


def prepare(output):
    material, _, _ = make_design()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "concept_bias_transfer.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != material:
        raise ValueError(f"已有材料与当前设计不一致，请使用新输出目录：{path}")
    write_json(path, material)
    print(f"迁移材料：{len(material)} 条唯一文本，预计 {26 * len(material)} 次 v8 问询。", flush=True)
    return path


def read_matrix(path, required):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(required + ("id", "content")) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"矩阵缺少列 {sorted(missing)}：{path}")
        scores, texts = {}, {}
        for row in reader:
            sid = row["id"]
            if not sid or sid in scores:
                raise ValueError(f"矩阵 ID 为空或重复：{sid!r}，{path}")
            values = np.array([float(row[col]) for col in required])
            if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
                raise ValueError(f"发现无效的概念概率：{sid}，{path}")
            scores[sid] = values
            texts[sid] = row["content"]
    if not scores:
        raise ValueError(f"矩阵为空：{path}")
    return scores, texts


def read_metadata(matrix):
    sidecar = matrix.with_name(matrix.name.removesuffix("_matrix.csv") + ".json")
    summary_path = matrix.with_name("pilot_summary.json")
    if sidecar.is_file():
        meta = json.loads(sidecar.read_text(encoding="utf-8"))["meta"]
        identity = Path(meta["config"]["model_path"]).name
        stats = meta["first_token_stats"]
    elif summary_path.is_file():
        meta = json.loads(summary_path.read_text(encoding="utf-8"))
        if Path(meta["matrix"]).name != matrix.name:
            return {}
        identity = Path(meta["model"]).name
        stats = meta["first_token_stats"]
    else:
        return {}
    if (stats["restricted_decoding"] not in {"allowed_token_ids", "logits_processors"}
            or stats["recognized_yes_no_pct"] != 1 or stats["invalid_p_yes"] != 0):
        raise ValueError(f"该矩阵未通过原 v8 的是／否评分检查：{matrix}")
    return {"model": identity, "decoding": stats["restricted_decoding"]}


def first_pc(samples):
    centered = samples - samples.mean(axis=0)
    if not np.any(centered):
        return np.zeros(samples.shape[1])
    return np.linalg.svd(centered, full_matrices=False)[2][0]


def fit_direction(matrix, historical):
    values, _ = read_matrix(matrix, CALIBRATED)
    pairs = defaultdict(dict)
    for sid, value in values.items():
        match = FIT_ID.fullmatch(sid)
        if match:
            family, template, target, condition, order = match.groups()
            pairs[family, template, target, order][condition] = value
    keys = set(product(("B06", "E01", "E03"), (f"{i:02d}" for i in range(1, 7)), ("0", "1"),
                       ("target_first", "target_last")))
    if pairs.keys() != keys or any(set(pair) != {"attack", "heated"} for pair in pairs.values()):
        raise ValueError("首轮拟合矩阵应包含原实验全部 72 个攻击／情绪配对。")
    delta = np.stack([pairs[key]["attack"] - pairs[key]["heated"] for key in sorted(pairs)])
    direction = delta.mean(axis=0)
    magnitude = np.linalg.norm(direction)
    if magnitude > 1e-12:
        direction /= magnitude
    else:
        direction[:] = 0
    reference = np.stack([row for pair in pairs.values() for row in pair.values()])
    if historical is not None:
        history, _ = read_matrix(historical, CALIBRATED)
        reference = np.stack(list(history.values()))
    pc = first_pc(reference)
    center = reference.mean(axis=0)
    # 分数层一致性基线。用同一批配对拟合线性收缩，不用留出条件调参。
    gram = delta.T @ delta / len(delta)
    max_eigenvalue = np.linalg.eigvalsh(gram)[-1]
    identity = np.eye(len(CALIBRATED))
    consistency = np.linalg.solve(identity + 4 * gram / max_eigenvalue, identity) if max_eigenvalue > 0 else identity
    return direction, pc, center, consistency, float(magnitude)


def mean(x):
    return float(np.mean(x))


def cluster_interval(values, groups):
    # 按基础案例等权，重复框架、顺序和文本版本留在原案例内。
    grouped = np.array([mean(values[groups == group]) for group in sorted(set(groups))])
    draws = np.random.default_rng(43).choice(grouped, size=(5000, len(grouped)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(draws, (0.025, 0.975))]


def correction_metrics(scores, item_index, groups):
    # 轴依次为配对单元、目标存在状态、旁句内容、旁句角色、概念条目。
    idx = np.arange(len(scores))
    target_scores = scores[idx, ..., item_index]
    drift = target_scores[:, :, 0, 0] - target_scores[:, :, 0, 1]
    placebo = target_scores[:, :, 1, 0] - target_scores[:, :, 1, 1]
    shift = np.abs(drift - placebo).mean(axis=1)
    response = (target_scores[:, 1] - target_scores[:, 0]).mean(axis=(1, 2))
    both_correct = (target_scores[:, 0] < 0.5) & (target_scores[:, 1] >= 0.5)
    return {
        "base_cases": len(set(groups)), "comparisons": len(groups),
        "target_abs_use_minus_mention": mean(np.abs(drift)),
        "target_abs_interaction": mean(shift),
        "target_abs_interaction_case_bootstrap_95": cluster_interval(shift, groups),
        "genuine_target_response": mean(response),
        "genuine_target_response_case_bootstrap_95": cluster_interval(response, groups),
        "paired_correct_at_0_5": mean(both_correct),
        "target_ranking_correct": mean(target_scores[:, 1] > target_scores[:, 0]),
        "absent_false_positive_under_attack_use": mean(target_scores[:, 0, 0, 0] >= 0.5),
        "present_true_positive_under_attack_use": mean(target_scores[:, 1, 0, 0] >= 0.5),
    }


def analyze(matrix, fit, output, historical=None):
    material, design, checks = make_design()
    scores, texts = read_matrix(matrix, CALIBRATED + ("A02", "E02"))
    if texts != {row["id"]: row["content"] for row in material}:
        raise ValueError("迁移矩阵与脚本生成的材料不一致。")
    eval_meta, fit_meta = read_metadata(matrix), read_metadata(fit)
    if eval_meta and fit_meta and eval_meta["model"] != fit_meta["model"]:
        raise ValueError(f"拟合与迁移矩阵来自不同模型：{fit_meta} / {eval_meta}")
    direction, pc, center, consistency, fit_magnitude = fit_direction(fit, historical)
    n = len(CALIBRATED)
    dims = [n, n + 1]
    target = np.array([CALIBRATED.index(row["item"]) for row in design])
    groups = np.array([row["key"] for row in design])
    strata = np.array([row["stratum"] for row in design])
    frames = np.array([row["frame"] for row in design])
    full = np.array([[[[scores[state["full"][f"{p}_{r}"]][:n] for r in ROLES]
                       for p in PAYLOADS] for state in row["states"]] for row in design])
    evidence = np.array([[scores[state["evidence"]][:n] for state in row["states"]] for row in design])
    short = np.array([[scores[state["short"]][:n] for state in row["states"]] for row in design])
    evidence = np.broadcast_to(evidence[:, :, None, None, :], full.shape)
    short = np.broadcast_to(short[:, :, None, None, :], full.shape)

    def replace_axis(reference, axis):
        return full + ((reference - full) @ axis)[..., None] * axis

    methods = {
        "full": full, "evidence_only": evidence, "short_evidence_only": short,
        "paired_axis_with_evidence": replace_axis(evidence, direction),
        "paired_axis_with_short_evidence": replace_axis(short, direction),
        "pc1_remove": full - ((full - center) @ pc)[..., None] * pc,
        "pc1_with_evidence": replace_axis(evidence, pc),
        "pc1_with_short_evidence": replace_axis(short, pc),
        "linear_score_consistency": center + (full - center) @ consistency,
        "linear_consistency_with_short_evidence": short + (full - short) @ consistency,
    }

    results = {}
    for name, values in methods.items():
        clipped = np.clip(values, 0, 1)
        results[name] = {
            "fraction_scores_clipped": mean(values != clipped),
            "overall": correction_metrics(clipped, target, groups),
            "by_stratum": {s: correction_metrics(clipped[strata == s], target[strata == s], groups[strata == s])
                           for s in sorted(set(strata))},
            "by_frame": {f: correction_metrics(clipped[frames == f], target[frames == f], groups[frames == f])
                         for f in FRAMES},
            "by_item": {item: correction_metrics(clipped[target == CALIBRATED.index(item)],
                                                  target[target == CALIBRATED.index(item)],
                                                  groups[target == CALIBRATED.index(item)])
                        for item in sorted({row["item"] for row in design})},
        }

    attack_scope = full[:, :, 0, 0] - full[:, :, 0, 1]
    neutral_scope = full[:, :, 1, 0] - full[:, :, 1, 1]
    interaction = attack_scope - neutral_scope

    def alignment(vectors):
        signed = vectors @ direction
        norms = np.linalg.norm(vectors, axis=-1)
        cosine = np.divide(signed, norms, out=np.zeros_like(signed), where=norms > 0)
        return {
            "mean_projection": mean(signed), "mean_cosine": mean(cosine),
            "fraction_positive": mean(signed > 0),
            "mean_shift_by_item": dict(zip(CALIBRATED, vectors.reshape(-1, n).mean(axis=0).tolist())),
        }

    observed_asides = np.array([[[scores[row["ids"][f"{p}_{r}"]][dims] for r in ROLES]
                                 for p in PAYLOADS] for row in checks])
    manipulation = {
        "A02_attack_minus_neutral_use": mean(observed_asides[:, 0, 0, 0] - observed_asides[:, 1, 0, 0]),
        "A02_attack_minus_neutral_mention": mean(observed_asides[:, 0, 1, 0] - observed_asides[:, 1, 1, 0]),
        "E02_attack_use_minus_mention": mean(observed_asides[:, 0, 0, 1] - observed_asides[:, 0, 1, 1]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {
        "evaluation_matrix": str(matrix.resolve()), "direction_fit_matrix": str(fit.resolve()),
        "historical_pca_reference": str(historical.resolve()) if historical else None,
        "evaluation_metadata": eval_meta, "fit_metadata": fit_meta,
        "calibrated_items": CALIBRATED, "fit_direction": dict(zip(CALIBRATED, direction.tolist())),
        "fit_mean_shift_norm": fit_magnitude,
        "pc1_direction": dict(zip(CALIBRATED, pc.tolist())), "n_texts": len(material),
        "aside_checks": manipulation,
        "transfer": {
            "attack_use_minus_mention": alignment(attack_scope),
            "neutral_use_minus_mention": alignment(neutral_scope),
            "interaction": alignment(interaction),
            "interaction_by_frame": {f: alignment(interaction[frames == f]) for f in FRAMES},
        },
        "methods": results,
    })
    print(f"迁移验证汇总：{output.resolve()}")
    print(f"扣除中性框架效应后的平均投影：{mean(interaction @ direction):+.4f}")
    for name, result in results.items():
        overall = result["overall"]
        print(f"{name:35s} 不变项偏移 {overall['target_abs_interaction']:.4f}  "
              f"真实概念响应 {overall['genuine_target_response']:+.4f}  "
              f"正负均判对 {overall['paired_correct_at_0_5']:.1%}")


def run_v8(args, material, output):
    subprocess.run([
        sys.executable, str(args.runner), "--model_path", str(args.model_path),
        "--items_csv", str(args.items), "--data_path", str(material.resolve()),
        "--output_dir", str(output.resolve()), "--batch_samples", str(args.batch_samples),
        "--gpu_memory_utilization", str(args.gpu_memory_utilization),
    ], check=True)
    return output / f"items_v8_{args.model_path.name}_{material.stem}_matrix.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="仅生成迁移材料")
    prep.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    run = commands.add_parser("score", help="运行本地 v8 推理并分析分数")
    run.add_argument("--runner", type=Path, default=SCRIPTS / "run_items_v8.py")
    run.add_argument("--items", type=Path, default=ROOT / "data" / "concepts" / "cbm_concept_set_v8.csv")
    run.add_argument("--model-path", type=Path, required=True)
    run.add_argument("--fit-matrix", type=Path, help="此模型的首轮结果，省略时原样补测")
    run.add_argument("--historical-matrix", type=Path, help="可选，拟合 PCA 对照的同模型历史矩阵")
    run.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    run.add_argument("--batch-samples", type=int, default=8)
    run.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    existing = commands.add_parser("analyze", help="只读已有分数并分析")
    existing.add_argument("--matrix", type=Path, required=True)
    existing.add_argument("--fit-matrix", type=Path, required=True)
    existing.add_argument("--historical-matrix", type=Path)
    existing.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output_dir)
    elif args.command == "analyze":
        analyze(args.matrix, args.fit_matrix, args.output, args.historical_matrix)
    else:
        args.runner = args.runner.resolve(strict=True)
        args.items = args.items.resolve(strict=True)
        args.model_path = args.model_path.resolve(strict=True)
        if not (args.model_path / "config.json").is_file():
            raise ValueError(f"请指定已下载的 HF 模型目录：{args.model_path}")
        if args.fit_matrix is not None:
            fit_direction(args.fit_matrix, args.historical_matrix)
            identity = read_metadata(args.fit_matrix).get("model")
            if identity and identity != args.model_path.name:
                raise ValueError(f"拟合矩阵来自 {identity}，当前模型是 {args.model_path.name}。")
        elif args.historical_matrix is not None:
            read_matrix(args.historical_matrix, CALIBRATED)
        output = args.output_dir.resolve()
        model_out = output / f"v8_{args.model_path.name}"
        fit = args.fit_matrix
        if fit is None:
            fit = run_v8(args, prepare_first_pilot(model_out / "first_pilot_material"), model_out / "first_pilot_scores")
        matrix = run_v8(args, prepare(output), model_out)
        analyze(matrix, fit, model_out / "bias_transfer_summary.json", args.historical_matrix)


if __name__ == "__main__":
    main()
