import os
import re
import torch
from datetime import datetime
from collections import defaultdict
from torch.utils.tensorboard import SummaryWriter

# 获取当前文件所在目录，用于构建相对路径
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_CURRENT_DIR)

# 日志文件路径 (相对于项目根目录)
LOG_PATH = os.path.join(_PROJECT_ROOT, "logs", "judge_qwen3_8b.log")

# TensorBoard 日志目录
TB_LOG_DIR = os.path.join(_PROJECT_ROOT, "logs", "tb_judge_qwen3_8b")
_writer = None
_global_step = 0

# A<->B 的镜像映射（chatbot_arena只有A/B两个选项）
CONSIST_MAP = {
    "A": "B",
    "B": "A",
}

# 最大日志输出长度（避免过长文本刷屏）
MAX_OUTPUT_LOG_LEN = 2000


def extract_answer_with_confidence(text):
    """
    从文本中提取答案，适配chatbot_arena格式（Qwen3适配版）
    返回 (answer, confidence, method) 三元组
    
    confidence 基于以下启发式规则：
    - 1.0: 标准 <answer>X</answer> 格式
    - 0.8: Final Answer: X 格式
    - 0.6: 在文本末尾找到独立的 A 或 B
    - 0.4: 在文本中找到 A 或 B（可能有歧义）
    """
    # 方法1: 查找 <answer> 标签（chatbot_arena标准格式，最高置信度）
    start = text.find("<answer>")
    if start != -1:
        end = text.find("</answer>", start)
        if end != -1:
            answer_text = text[start + 8:end].strip()
            if answer_text in ["A", "B"]:
                return answer_text, 1.0, "answer_tag"
    
    # 方法2: 查找 "Final Answer:" 格式
    start = text.find("Final Answer:")
    if start != -1:
        remaining = text[start + len("Final Answer:"):].lstrip()
        if remaining and remaining[0] in ["A", "B"]:
            return remaining[0], 0.8, "final_answer"
    
    tail = text[-100:] if len(text) > 100 else text
    match = re.search(r'(?:^|[\s\.:,;!\?])(A|B)(?:[\s\.:,;!\?]|$)', tail)
    if match:
        return match.group(1), 0.6, "tail_standalone"
    
    lower_text = text.lower()
    patterns = [
        r'(?:answer\s+is|choose|选择|选)\s*[:\s]?\s*(A|B)',
        r'(?:correct\s+answer\s+is|the\s+answer\s+is)\s*[:\s]?\s*(A|B)',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            ans = match.group(1).upper()
            if ans in ["A", "B"]:
                return ans, 0.5, "pattern_match"
    
    for char in reversed(text):
        if char in ["A", "B"]:
            return char, 0.3, "last_occurrence"
    
    return None, 0.0, "not_found"


def extract_answer(text):
    """
    从文本中提取答案（兼容旧接口）
    """
    ans, _, _ = extract_answer_with_confidence(text)
    return ans


def extract_think_content(text):
    """
    从文本中提取思考内容
    同时支持 <thinking>...</thinking> 和 <think>...</think> 标签
    """
    # 优先查找 <thinking> 标签（数据集格式）
    start = text.find("<thinking>")
    if start != -1:
        end = text.find("</thinking>", start)
        if end != -1:
            return text[start + 10:end].strip() 
    
    # 兜底查找 <think> 标签（Qwen3原生格式）
    start = text.find("<think>")
    if start != -1:
        end = text.find("</think>", start)
        if end != -1:
            return text[start + 7:end].strip()  
    
    return None


def safe_log(index, pid, cuda, txt):
    """
    可靠写日志，避免 logging/多线程抢占问题
    index: 可以是样本 idx，也可以是 'idx0,idx1' 这种字符串
    txt: 自己组织的一长串信息
    """
    try:
        t = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
        line = f"{t} | idx={index} | pid={pid} | cuda={cuda} | {txt}\n"
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        pass


def safe_log_output(index, pid, cuda, output_text):
    """
    记录模型的完整输出（截断过长文本）
    """
    try:
        t = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
        # 截断过长输出
        if len(output_text) > MAX_OUTPUT_LOG_LEN:
            truncated = output_text[:MAX_OUTPUT_LOG_LEN] + f"... [TRUNCATED, total {len(output_text)} chars]"
        else:
            truncated = output_text
        truncated = truncated.replace("\n", "\\n")
        line = f"{t} | idx={index} | pid={pid} | cuda={cuda} | OUTPUT | {truncated}\n"
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        pass


def get_tb_writer():
    """获取全局 TensorBoard writer"""
    global _writer
    if _writer is None:
        os.makedirs(TB_LOG_DIR, exist_ok=True)
        _writer = SummaryWriter(log_dir=TB_LOG_DIR)
    return _writer


def compute_score(
    data_sources,
    solution_strs,
    ground_truths,
    extra_infos=None,
    consistency_weight: float = 1,
    return_dict: bool = False,
):
    """
    BatchRewardManager 对应的批量版 reward 函数。

    参数：
        data_sources:   List[str]，数据源（如 "chatbot_arena"）
        solution_strs:  List[str]，模型生成的文本
        ground_truths:  List[str]，标准答案（A 或 B）
        extra_infos:    List[dict]，包含 'index', 'permutation' 等字段
        consistency_weight: float，一致性奖励权重
        return_dict:    bool，是否返回详细信息字典
        
    返回：
        torch.tensor(scores, dtype=torch.float32)，长度 N
        或 {'reward_tensor': tensor, 'reward_extra_info': dict}
    """
    if extra_infos is None:
        extra_infos = [dict() for _ in range(len(solution_strs))]

    pid = os.getpid()
    cuda_device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "CPU"
    N = len(solution_strs)
    scores = [0.0] * N
    answers = [None] * N
    confidences = [0.0] * N
    extraction_methods = [None] * N
    pair_ids = [None] * N
    permutations = [None] * N
    idx_list = [None] * N
    correctness_scores = [0.0] * N
    format_scores = [0.0] * N
    length_scores = [0.0] * N
    consistency_scores = [0.0] * N

    # 添加分量列表用于统计
    corr_list = []
    format_list = []
    length_list = []
    confidence_list = []

    # ========= 1. 先算基础 reward =========
    for i in range(N):
        extra = extra_infos[i] or {}

        idx = extra.get("index", i)
        idx_list[i] = idx

        try:
            idx_int = int(idx)
        except Exception:
            idx_int = i  

        perm = extra.get("permutation", idx_int % 2)
        permutations[i] = perm
        
        pair_id = idx_int // 2
        pair_ids[i] = pair_id

        sol = solution_strs[i]
        gt = ground_truths[i]

        safe_log_output(idx, pid, cuda_device, sol)

        ans, confidence, method = extract_answer_with_confidence(sol)
        answers[i] = ans
        confidences[i] = confidence
        extraction_methods[i] = method
        confidence_list.append(confidence)

        if gt is None:
            base_score = 0.0
            score_corr = 0.0
            bonus_format = 0.0
            length_reward = 0.0
        else:
            score_corr = 1.0 if ans == gt else -1.0

            bonus_format = 0.3 if "<answer>" in sol and "</answer>" in sol else -0.3

            think_content = extract_think_content(sol)
            if think_content is not None:
                think_len = len(think_content)
                if think_len < 500:
                    length_reward = -0.1      
                elif think_len < 2000:
                    length_reward = 0.1      
                elif think_len <= 3500:
                    length_reward = 0.2     
                elif think_len <= 5000:
                    length_reward = 0.1       
                else:
                    length_reward = -0.1    
            else:
                length_reward = -0.1

            base_score = score_corr + bonus_format + length_reward

        scores[i] = float(base_score)
        correctness_scores[i] = float(score_corr)
        format_scores[i] = float(bonus_format)
        length_scores[i] = float(length_reward)

        # 收集各分量
        corr_list.append(score_corr)
        format_list.append(bonus_format)
        length_list.append(length_reward)

        # ==== log 基础信息（含置信度和提取方法） ====
        safe_log(
            idx,
            pid,
            cuda_device,
            (
                f"BASE | i={i} | pair_id={pair_id} | perm={perm} | "
                f"ans={ans} | gt={gt} | confidence={confidence:.2f} | method={method} | "
                f"base_score={base_score:.3f} | "
                f"corr={score_corr:.3f} | fmt={bonus_format:.3f} | len={length_reward:.3f}"
            ),
        )

    # ========= 2. 在 batch 内做成对一致性奖励 =========
    # group[ pair_id ][ permutation ] = [本 batch 中所有出现位置 i，按出现顺序]
    group = defaultdict(lambda: {0: [], 1: []})
    for i, (pid_, perm_) in enumerate(zip(pair_ids, permutations)):
        if pid_ is None:
            continue
        if perm_ not in (0, 1):
            continue
        group[pid_][perm_].append(i)


    for pid_, perm_dict in group.items():
        idxs0 = perm_dict[0]
        idxs1 = perm_dict[1]

        m = min(len(idxs0), len(idxs1))
        if m == 0:
            continue

        for t in range(m):
            i0 = idxs0[t]
            i1 = idxs1[t]

            idx0 = idx_list[i0]
            idx1 = idx_list[i1]

            a0 = answers[i0]
            a1 = answers[i1]

            if a0 not in CONSIST_MAP or a1 is None:
                safe_log(
                    f"{idx0},{idx1}",
                    pid,
                    cuda_device,
                    (
                        f"PAIR_SKIP | pair_id={pid_} | t={t} | "
                        f"i0={i0},idx0={idx0},ans0={a0},conf0={confidences[i0]:.2f} | "
                        f"i1={i1},idx1={idx1},ans1={a1},conf1={confidences[i1]:.2f} | "
                        "reason=invalid_answer_for_mapping"
                    ),
                )
                continue


            mapped = CONSIST_MAP.get(a0)
            is_consistent = (mapped == a1)

            if is_consistent:
                pair_bonus = consistency_weight
                scores[i0] += pair_bonus 
                scores[i1] += pair_bonus 
            else:
                pair_bonus = -consistency_weight
                scores[i0] += pair_bonus 
                scores[i1] += pair_bonus 
            consistency_scores[i0] += pair_bonus
            consistency_scores[i1] += pair_bonus

            # ==== log一致性奖励 ====
            safe_log(
                f"{idx0},{idx1}",
                pid,
                cuda_device,
                (
                    "PAIR_CHECK | "
                    f"pair_id={pid_} | t={t} | "
                    f"i0={i0},idx0={idx0},ans0={a0},conf0={confidences[i0]:.2f} | "
                    f"i1={i1},idx1={idx1},ans1={a1},conf1={confidences[i1]:.2f} | "
                    f"mapped(ans0)={mapped} | "
                    f"is_consistent={is_consistent} | "
                    f"pair_bonus={pair_bonus:.3f} | "
                    f"final_score0={scores[i0]:.3f} | "
                    f"final_score1={scores[i1]:.3f}"
                ),
            )

    # ========= 3. 记录到 TensorBoard =========
    global _global_step
    writer = get_tb_writer()

    def safe_mean(xs):
        return float(sum(xs) / max(len(xs), 1)) if xs else 0.0

    mean_corr = safe_mean(corr_list)
    mean_format = safe_mean(format_list)
    mean_length = safe_mean(length_list)
    mean_consistency = safe_mean(consistency_scores)
    mean_confidence = safe_mean(confidence_list)
    mean_total = safe_mean(scores)

    writer.add_scalar("reward/correctness", mean_corr, _global_step)
    writer.add_scalar("reward/format", mean_format, _global_step)
    writer.add_scalar("reward/length", mean_length, _global_step)
    writer.add_scalar("reward/consistency", mean_consistency, _global_step)
    writer.add_scalar("reward/confidence", mean_confidence, _global_step)
    writer.add_scalar("reward/total", mean_total, _global_step)

    _global_step += 1

    rewards_tensor = torch.tensor(scores, dtype=torch.float32)
    if not return_dict:
        return rewards_tensor
    reward_extra_info = {
        "correctness": [float(x) for x in correctness_scores],
        "format": [float(x) for x in format_scores],
        "length": [float(x) for x in length_scores],
        "consistency": [float(x) for x in consistency_scores],
        "confidence": [float(x) for x in confidences],
        "extraction_method": extraction_methods,
        "total": [float(x) for x in scores],
    }
    return {
        "reward_tensor": rewards_tensor,
        "reward_extra_info": reward_extra_info,
    }
