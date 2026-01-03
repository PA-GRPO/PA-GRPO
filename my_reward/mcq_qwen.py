import os
import torch
from datetime import datetime
from collections import defaultdict, Counter
from torch.utils.tensorboard import SummaryWriter

# 获取当前文件所在目录，用于构建相对路径
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_CURRENT_DIR)

# 日志文件路径 (相对于项目根目录)
LOG_PATH = os.path.join(_PROJECT_ROOT, "logs", "mcq_qwen3_8b.log")

# TensorBoard 日志目录
TB_LOG_DIR = os.path.join(_PROJECT_ROOT, "logs", "tb_mcq_qwen3_8b")
_writer = None
_global_step = 0


def map_to_canonical(ans, permutation):
    """
    根据 permutation 字符串动态映射到原始选项。
    
    例如 permutation="BCDA"：
    - 题目选项 A 对应 permutation[0] -> 原题 B
    - 题目选项 B 对应 permutation[1] -> 原题 C
    - 题目选项 C 对应 permutation[2] -> 原题 D
    - 题目选项 D 对应 permutation[3] -> 原题 A
    
    参数：
        ans: 模型输出的答案（A/B/C/D）
        permutation: 当前题目的选项排列方式（如 "BCDA", "DCBA" 等）
    
    返回：
        映射到原始选项的答案（A/B/C/D），如果无效则返回 None
    """
    CANONICAL_CHOICES = "ABCD"
    if not ans:
        return None
    ans = ans.upper()
    if ans not in CANONICAL_CHOICES:
        return None
    
    if not permutation or len(permutation) != 4:
        return ans
    
    try:
        idx = CANONICAL_CHOICES.index(ans)
        return permutation[idx]
    except (IndexError, ValueError):
        return None

def extract_answer(text):
    """
    从文本中提取 <answer>X</answer> 格式的答案，X ∈ {A,B,C,D}
    """
    import re
    # 查找 <answer>...</answer> 标签
    match = re.search(r'<answer>\s*([A-D])\s*</answer>', text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None

def extract_think_content(text):
    """
    从文本中提取 <thinking>...</thinking> 标签内的内容
    """
    import re
    match = re.search(r'<thinking>(.*?)</thinking>', text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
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
    
    使用跨 permutation 的对应位置配对一致性奖励：
    - original_index: 表示同一原始题目
    - permutation: 表示选项排列方式 (ABCD/BADC/CDAB/DCBA/ACBD 等)
    
    一致性奖励计算方式（参考 math2_qwen.py）：
    假设有5种 permutation，每种有8个 rollout：
      perm1: r1 r2 r3 r4 r5 r6 r7 r8
      perm2: r1 r2 r3 r4 r5 r6 r7 r8
      perm3: r1 r2 r3 r4 r5 r6 r7 r8
      perm4: r1 r2 r3 r4 r5 r6 r7 r8
      perm5: r1 r2 r3 r4 r5 r6 r7 r8
    
    一致性是在竖向计算的：perm1的r1 vs perm2的r1 vs perm3的r1 vs perm4的r1 vs perm5的r1
    即：跨 permutation 的对应位置的 response 之间计算一致性
    
    参数：
        data_sources:   List[str]，一般用不上
        solution_strs:  List[str]，模型生成的文本
        ground_truths:  List[str] 或 None，标准答案
        extra_infos:    List[dict]，必须包含 'original_index' 和 'permutation' 字段
    
    返回：
        torch.tensor(scores, dtype=torch.float32)，长度 N
    """
    if extra_infos is None:
        extra_infos = [dict() for _ in range(len(solution_strs))]

    pid = os.getpid()
    cuda_device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "CPU"

    N = len(solution_strs)
    scores = [0.0] * N
    answers = [None] * N
    canonical_answers = [None] * N  # 映射回原始选项的答案
    original_indices = [None] * N
    permutations = [None] * N
    correctness_scores = [0.0] * N
    format_scores = [0.0] * N
    length_scores = [0.0] * N
    consistency_scores = [0.0] * N

    # 添加分量列表用于统计
    corr_list = []
    format_list = []
    length_list = []
    consistency_list = []

    # ========= 1. 先算基础 reward  =========
    for i in range(N):
        extra = extra_infos[i] or {}

        # 从 extra_info 读取关键字段
        original_idx = extra.get("original_index", i)
        permutation = extra.get("permutation", "ABCD")
        
        original_indices[i] = original_idx
        permutations[i] = permutation

        sol = solution_strs[i]
        gt = ground_truths[i]

        ans = extract_answer(sol)
        answers[i] = ans
        
        # 将答案映射回原始选项（canonical answer）- 使用通用映射函数
        canonical_ans = map_to_canonical(ans, permutation)
        canonical_answers[i] = canonical_ans

        # ==== 原始打分逻辑 ====
        if gt is None:
            base_score = 0.0
            score_corr = 0.0
            bonus_format = 0.0
            length_reward = 0.0
        else:
            # 正确性判断：使用 canonical_ans 与 gt 比较（gt 应该是原始选项）
            # 如果无法解析出 canonical_ans（格式错或 permutation 错），算作错误
            if canonical_ans is None:
                score_corr = -1.0
            else:
                score_corr = 1.0 if canonical_ans == gt else -1.0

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

        # ==== log 基础信息 ====
        safe_log(
            original_idx,
            pid,
            cuda_device,
            (
                f"BASE | i={i} | original_idx={original_idx} | perm={permutation} | "
                f"ans={ans} | canonical_ans={canonical_ans} | gt={gt} | "
                f"base_score={base_score}"
            ),
        )

    # ========= 2. 跨 permutation 按对应位置配对，计算一致性奖励 =========
    # group[original_idx][permutation] = [本 batch 中所有出现位置 i，按出现顺序]
    group = defaultdict(lambda: defaultdict(list))
    for i in range(N):
        orig_idx = original_indices[i]
        perm = permutations[i]
        if orig_idx is not None and perm is not None:
            group[orig_idx][perm].append(i)

    # 对每个 original_idx，跨 permutation 按对应位置配对
    for orig_idx, perm_dict in group.items():
        all_perms = list(perm_dict.keys())
        if len(all_perms) <= 1:
            continue
        
        min_rollouts = min(len(perm_dict[p]) for p in all_perms)
        if min_rollouts == 0:
            continue
        
        for t in range(min_rollouts):
            indices_at_t = [perm_dict[p][t] for p in all_perms]
            
            canonical_answers_at_t = [canonical_answers[i] for i in indices_at_t]
            valid_answers = [ans for ans in canonical_answers_at_t if ans is not None]
            
            if len(valid_answers) == 0:
                safe_log(
                    orig_idx,
                    pid,
                    cuda_device,
                    f"CROSS_PERM_SKIP | original_idx={orig_idx} | t={t} | reason=no_valid_answers | indices={indices_at_t}",
                )
                continue
            
            # 计算众数
            answer_counter = Counter(valid_answers)
            consensus_ans, max_count = answer_counter.most_common(1)[0]
            
            has_strong_consensus = (max_count >= 3)
            
            if not has_strong_consensus:
                safe_log(
                    orig_idx,
                    pid,
                    cuda_device,
                    f"CROSS_PERM_WEAK_CONSENSUS | original_idx={orig_idx} | t={t} | max_count={max_count} < 3 | giving negative reward to all | answers={valid_answers}",
                )
                for i in indices_at_t:
                    consistency_bonus = -consistency_weight
                    scores[i] += consistency_bonus
                    consistency_scores[i] += consistency_bonus
                    consistency_list.append(consistency_bonus)
                continue
            
            
            for i in indices_at_t:
                canonical_ans = canonical_answers[i]
                
                if canonical_ans is None:
                    consistency_bonus = -consistency_weight
                elif canonical_ans == consensus_ans:
                    consistency_bonus = consistency_weight
                else:
                    consistency_bonus = -consistency_weight
                
                scores[i] += consistency_bonus
                consistency_scores[i] += consistency_bonus
                consistency_list.append(consistency_bonus)
                                
            # ==== log 该位置的一致性信息 ====
            safe_log(
                orig_idx,
                pid,
                cuda_device,
                (
                    f"CROSS_PERM_CONSENSUS | original_idx={orig_idx} | t={t} | "
                    f"num_perms={len(all_perms)} | "
                    f"consensus_ans={consensus_ans} | max_count={max_count} | "
                    f"canonical_answers={canonical_answers_at_t} | "
                    f"indices={indices_at_t}"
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
    mean_consistency = safe_mean(consistency_list) if consistency_list else 0.0
    mean_total = safe_mean(scores)

    writer.add_scalar("reward/correctness", mean_corr, _global_step)
    writer.add_scalar("reward/format", mean_format, _global_step)
    writer.add_scalar("reward/length", mean_length, _global_step)
    writer.add_scalar("reward/consistency", mean_consistency, _global_step)
    writer.add_scalar("reward/total", mean_total, _global_step)

    _global_step += 1

    # ==== 最终汇总 log ====
    safe_log(
        "BATCH_SUMMARY",
        pid,
        cuda_device,
        (
            f"N={N} | "
            f"mean_corr={mean_corr:.3f} | "
            f"mean_format={mean_format:.3f} | "
            f"mean_length={mean_length:.3f} | "
            f"mean_consistency={mean_consistency:.3f} | "
            f"mean_total={mean_total:.3f}"
        ),
    )

    rewards_tensor = torch.tensor(scores, dtype=torch.float32)
    if not return_dict:
        return rewards_tensor
    reward_extra_info = {
        "correctness": [float(x) for x in correctness_scores],
        "format": [float(x) for x in format_scores],
        "length": [float(x) for x in length_scores],
        "consistency": [float(x) for x in consistency_scores],
        "total": [float(x) for x in scores],
    }
    return {
        "reward_tensor": rewards_tensor,
        "reward_extra_info": reward_extra_info,
    }
