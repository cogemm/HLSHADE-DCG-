import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# ===================== Problem: DC2-DTLZ1 (3 objectives) =====================
class DC2_DTLZ1:
    def __init__(self, dim=10, n_obj=3):
        self.dim = dim
        self.n_obj = n_obj

    def bounds(self):
        xl = np.zeros(self.dim, dtype=np.float32)
        xu = np.ones(self.dim, dtype=np.float32)
        return xl, xu

    def evaluate(self, X):
        """
        返回:
          F: (N,3)
          CV: (N,) 约束违反度（>=0）
          G:  (N,?) 约束值
        """
        X = np.asarray(X, dtype=np.float32)
        N = X.shape[0]
        M = self.n_obj

        # DTLZ1 g function
        g = 100 * (self.dim - M + 1 + np.sum((X[:, M - 1:] - 0.5) ** 2 - np.cos(20 * np.pi * (X[:, M - 1:] - 0.5)),
                                             axis=1))

        f = np.zeros((N, M), dtype=np.float32)
        f[:, 0] = 0.5 * (1 + g) * X[:, 0] * X[:, 1]
        f[:, 1] = 0.5 * (1 + g) * X[:, 0] * (1 - X[:, 1])
        f[:, 2] = 0.5 * (1 + g) * (1 - X[:, 0])

        # DC2 约束: |sum(f)-4/3| <= band
        sumF = np.sum(f, axis=1)
        band = 1e-3
        # 这里的 band 稍微放宽一点点以适应数值误差，实际约束通常极为严格
        g1 = np.abs(sumF - 4.0 / 3.0) - band

        CV = np.maximum(g1, 0.0).astype(np.float32)
        G = np.vstack([g1]).T.astype(np.float32)
        return f, CV, G

    def get_pf(self, n_points=4000):
        # 粗略生成参考 PF（仅用于 IGD/HV 参考）
        rng = np.random.default_rng(0)
        # DC2-DTLZ1 的 PF 位于 sum(f) = 4/3 上且非负
        # 使用 Dirichlet 分布采样可以较好地生成单纯形上的点
        X_samples = rng.dirichlet(np.ones(3), n_points).astype(np.float32)
        # 缩放到 sum = 4/3
        F = X_samples * (4.0 / 3.0)
        return F

    def hv_ref_upper_bound(self):
        # 固定参考点
        return np.array([2.0, 2.0, 2.0], dtype=np.float64)


# ===================== Utils: Metrics & Sorting =====================
def igd(PF_ref, F):
    PF_ref = np.asarray(PF_ref, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    if len(F) == 0:
        return np.inf
    # 计算每个 PF_ref 点到最近 F 点的距离
    # 为了防止内存爆炸，如果点太多可以使用 cdist 或分块
    try:
        from scipy.spatial.distance import cdist
        d = cdist(PF_ref, F)
        return float(np.mean(np.min(d, axis=1)))
    except ImportError:
        d = np.sqrt(((PF_ref[:, None, :] - F[None, :, :]) ** 2).sum(axis=2))
        return float(np.mean(np.min(d, axis=1)))


def fast_nondominated_sort(F):
    """
    返回一个列表，其中 list[0] 是第一层前沿的索引，list[1] 是第二层，依此类推。
    """
    F = np.asarray(F, dtype=np.float64)
    N = F.shape[0]

    dominate_count = np.zeros(N, dtype=int)
    dominated_by = [[] for _ in range(N)]
    fronts = [[]]

    # 简单的两两比较 O(M*N^2)
    for i in range(N):
        for j in range(i + 1, N):
            # i dominates j?
            if np.all(F[i] <= F[j]) and np.any(F[i] < F[j]):
                dominated_by[i].append(j)
                dominate_count[j] += 1
            # j dominates i?
            elif np.all(F[j] <= F[i]) and np.any(F[j] < F[i]):
                dominated_by[j].append(i)
                dominate_count[i] += 1

    for i in range(N):
        if dominate_count[i] == 0:
            fronts[0].append(i)

    i = 0
    while len(fronts[i]) > 0:
        next_front = []
        for p in fronts[i]:
            for q in dominated_by[p]:
                dominate_count[q] -= 1
                if dominate_count[q] == 0:
                    next_front.append(q)
        i += 1
        if len(next_front) > 0:
            fronts.append(next_front)
        else:
            break

    return fronts


def calc_crowding_distance(F):
    """
    计算拥挤距离 (NSGA-II)
    """
    F = np.asarray(F, dtype=np.float64)
    N, M = F.shape
    dist = np.zeros(N)

    if N <= 2:
        return np.full(N, np.inf)

    for m in range(M):
        # 对第 m 个目标排序
        idx = np.argsort(F[:, m])
        dist[idx[0]] = np.inf
        dist[idx[-1]] = np.inf

        f_min = F[idx[0], m]
        f_max = F[idx[-1], m]

        if f_max - f_min <= 1e-10:
            continue

        # 累加距离
        norm = f_max - f_min
        dist[idx[1:-1]] += (F[idx[2:], m] - F[idx[:-2], m]) / norm

    return dist


def hypervolume_metrics(F, ref_raw, mc_samples=10000, seed=0):
    if F is None or len(F) == 0:
        return 0.0, 0.0

    F = np.asarray(F, dtype=np.float64)
    ref_raw = np.asarray(ref_raw, dtype=np.float64)

    # 简单的剔除被支配点 (Fast Pruning)
    # 仅保留在参考点范围内的点
    mask = np.all(F <= ref_raw, axis=1)
    F = F[mask]
    if len(F) == 0:
        return 0.0, 0.0

    # 获取非支配解
    fronts = fast_nondominated_sort(F)
    if not fronts or not fronts[0]:
        return 0.0, 0.0
    F_nd = F[fronts[0]]

    # 尝试使用 Pygmo 计算精确 HV
    try:
        import pygmo as pg
        hv_algo = pg.hypervolume(F_nd)
        hv_raw = hv_algo.compute(ref_raw)
        # 计算归一化 HV (nHV) 近似值
        ideal = np.min(F_nd, axis=0)
        nadir = ref_raw
        diff = nadir - ideal
        diff[diff < 1e-6] = 1.0
        # 将 F_nd 归一化到 [0, 1]
        F_norm = (F_nd - ideal) / diff
        hv_algo_norm = pg.hypervolume(F_norm)
        nhv = hv_algo_norm.compute(np.ones_like(ref_raw))
        return float(hv_raw), float(nhv)
    except ImportError:
        pass

    # Monte Carlo 近似
    hv_raw_vol = np.prod(ref_raw)  # 假设 ideal 是 0
    # 实际上我们只计算 ref_raw 内的体积比例
    # 这里简单处理：仅返回原始 HV 的 MC 估计
    rng = np.random.default_rng(seed)
    mins = np.min(F_nd, axis=0)
    samples = rng.uniform(mins, ref_raw, size=(mc_samples, F_nd.shape[1]))

    # 检查样本是否被任意 F_nd 支配
    # dominance: F_nd <= sample
    # shape: (N_pf, N_sample, M)
    dominated = np.any(np.all(F_nd[:, None, :] <= samples[None, :, :], axis=2), axis=0)
    ratio = np.mean(dominated)

    total_vol = np.prod(ref_raw - mins)
    hv_val = ratio * total_vol

    # nHV 粗略估计
    return float(hv_val), float(ratio)  # ratio 近似 nHV


# ===================== Optimizer =====================
class HybridLSHADEOptimizerV4:
    def __init__(
            self,
            problem,
            max_nfe=60000,
            seed=42,
            snap_interval=10000,
            use_problem_hint=True,
    ):
        self.prob = problem
        self.max_nfe = int(max_nfe)
        self.seed = int(seed)
        self.snap_interval = int(snap_interval)
        self.use_problem_hint = bool(use_problem_hint)

        self.n_init = 200
        self.n_min = 80
        self.pop_size = self.n_init

        # L-SHADE Memory
        self.H = 6
        self.mem_F = np.full(self.H, 0.5, dtype=np.float32)
        self.mem_CR = np.full(self.H, 0.8, dtype=np.float32)
        self.k = 0
        self.archive = []  # 外部存档，用于 mutation
        self.rng = np.random.default_rng(self.seed)

        self.hv_ref_raw = self.prob.hv_ref_upper_bound()

    def polynomial_mutation(self, X, eta_m=20, prob=None):
        """ 多项式变异 (Numpy Vectorized) """
        if prob is None:
            prob = 1.0 / self.prob.dim

        X_mut = X.copy()
        N, D = X.shape
        xl, xu = self.prob.bounds()

        # 随机选择要变异的基因
        mask = self.rng.random((N, D)) < prob

        if np.sum(mask) == 0:
            return X_mut

        # 获取需要变异的值
        val = X[mask]
        lb = np.tile(xl, (N, 1))[mask]
        ub = np.tile(xu, (N, 1))[mask]

        r = self.rng.random(len(val))
        delta1 = (val - lb) / (ub - lb + 1e-10)
        delta2 = (ub - val) / (ub - lb + 1e-10)

        mut_pow = 1.0 / (eta_m + 1.0)

        deltaq = np.zeros_like(val)

        # 前半部分
        m1 = r < 0.5
        xy1 = 1.0 - delta1[m1]
        val1 = 2.0 * r[m1] + (1.0 - 2.0 * r[m1]) * (xy1 ** (eta_m + 1.0))
        deltaq[m1] = (val1 ** mut_pow) - 1.0

        # 后半部分
        m2 = ~m1
        xy2 = 1.0 - delta2[m2]
        val2 = 2.0 * (1.0 - r[m2]) + 2.0 * (r[m2] - 0.5) * (xy2 ** (eta_m + 1.0))
        deltaq[m2] = 1.0 - (val2 ** mut_pow)

        val_mut = val + deltaq * (ub - lb)
        val_mut = np.clip(val_mut, lb, ub)

        X_mut[mask] = val_mut
        return X_mut

    def run(self, out_dir=Path("./output_hybrid_opt")):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        PF_ref = self.prob.get_pf(2000)

        # 1. Initialization
        xl, xu = self.prob.bounds()
        X = self.rng.uniform(xl, xu, (self.pop_size, self.prob.dim)).astype(np.float32)
        F, CV, _ = self.prob.evaluate(X)
        nfe = self.pop_size
        gen = 0

        history = []
        next_snap = self.snap_interval
        sumF_best = (4.0 / 3.0)

        while nfe < self.max_nfe:
            gen += 1
            progress = nfe / self.max_nfe

            # Epsilon Schedule (Strict -> Loose -> Strict or Decay)
            # 这里的策略：前期较大允许探索，后期收紧
            eps_select = 0.5 * (1 - progress) ** 4 + 1e-6
            eps_metric = 1e-3 * (1 - progress) + 1e-6  # 仅用于统计

            # ===================== Vectorized Parameter Generation =====================
            # 为每个个体生成 F 和 CR
            idxs_r = self.rng.integers(0, self.H, self.pop_size)

            # Cauchy for F
            Fi = self.mem_F[idxs_r] + 0.1 * self.rng.standard_cauchy(self.pop_size)
            # 处理 F <= 0 或 F > 1
            while np.any(Fi <= 0):
                bad = Fi <= 0
                Fi[bad] = self.mem_F[idxs_r[bad]] + 0.1 * self.rng.standard_cauchy(np.sum(bad))
            Fi = np.clip(Fi, 0.0, 1.0)  # Clip > 1 to 1.0? Standard L-SHADE clips to 1

            # Normal for CR
            CRi = self.rng.normal(self.mem_CR[idxs_r], 0.1)
            CRi = np.clip(CRi, 0.0, 1.0)

            # ===================== Parent Selection (Current-to-pbest) =====================
            # 排序寻找 p-best
            # 混合排序标准：CV 优先，其次是与 sumF_best 的距离 (利用 hint)
            sumF = np.sum(F, axis=1)
            if self.use_problem_hint:
                # 距离 Hint 越近越好，CV 越小越好
                fitness_sort = np.argsort(CV * 1e4 + np.abs(sumF - sumF_best))
            else:
                fitness_sort = np.argsort(CV)

            p_best_rate = max(0.05, 0.2 * (1 - progress))  # 动态 p
            p_best_num = max(2, int(p_best_rate * self.pop_size))
            top_p_indices = fitness_sort[:p_best_num]

            # 随机选择 pbest
            idxs_pbest = self.rng.choice(top_p_indices, self.pop_size)
            X_pbest = X[idxs_pbest]

            # r1: 随机种群个体 (且 != i)
            idxs_r1 = self.rng.integers(0, self.pop_size, self.pop_size)
            # 简单的冲突处理：如果 r1==i，简单重抽一次（少量冲突可接受，追求速度）
            collision = (idxs_r1 == np.arange(self.pop_size))
            if np.any(collision):
                idxs_r1[collision] = self.rng.integers(0, self.pop_size, np.sum(collision))
            X_r1 = X[idxs_r1]

            # r2: 种群 + 存档
            if len(self.archive) > 0:
                X_arch = np.array(self.archive, dtype=np.float32)
                X_comb = np.vstack([X, X_arch])
            else:
                X_comb = X

            idxs_r2 = self.rng.integers(0, len(X_comb), self.pop_size)
            # 避免 r2 == r1 或 r2 == i 的逻辑较复杂，向量化通常忽略极低概率的冲突
            X_r2 = X_comb[idxs_r2]

            # ===================== Mutation & Crossover =====================
            # V = X + F * (X_pbest - X) + F * (X_r1 - X_r2)
            F_vec = Fi[:, None]
            V = X + F_vec * (X_pbest - X) + F_vec * (X_r1 - X_r2)

            # Binomial Crossover
            mask_rand = self.rng.random((self.pop_size, self.prob.dim)) < CRi[:, None]
            # 确保至少一个维度被变异 (j_rand)
            j_rand = self.rng.integers(0, self.prob.dim, self.pop_size)
            mask_rand[np.arange(self.pop_size), j_rand] = True

            U = np.where(mask_rand, V, X)

            # Bound Handling
            U = np.clip(U, xl, xu)

            # ===================== Polynomial Mutation =====================
            # 给定一个小概率进行多项式变异，增强局部开发和跳出能力
            U = self.polynomial_mutation(U, eta_m=20, prob=1.0 / self.prob.dim)
            U = np.clip(U, xl, xu).astype(np.float32)

            # ===================== Evaluation =====================
            F_off, CV_off, _ = self.prob.evaluate(U)
            nfe += self.pop_size

            # ===================== Environmental Selection =====================
            # 策略：合并 -> 根据 Epsilon 划分可行/不可行 ->
            # 可行部分：非支配排序 + 拥挤距离 (NSGA-II)
            # 不可行部分：按 CV 排序

            X_all = np.vstack([X, U])
            F_all = np.vstack([F, F_off])
            CV_all = np.hstack([CV, CV_off])

            N_all = len(X_all)
            indices = np.arange(N_all)

            # 1. 区分可行与不可行 (Epsilon constrained)
            is_feas = CV_all <= eps_select
            feas_idx = indices[is_feas]
            infeas_idx = indices[~is_feas]

            next_indices = []

            # 如果可行解已经足够多，主要在可行解里选
            if len(feas_idx) >= self.pop_size:
                # 对可行解做非支配排序
                F_feas = F_all[feas_idx]
                fronts = fast_nondominated_sort(F_feas)

                for front in fronts:
                    if len(next_indices) + len(front) <= self.pop_size:
                        next_indices.extend(feas_idx[front].tolist())
                    else:
                        # 需要截断，计算拥挤距离
                        curr_F = F_feas[front]
                        cd = calc_crowding_distance(curr_F)
                        # 降序排列
                        sort_cd = np.argsort(-cd)  # bigger distance first
                        n_need = self.pop_size - len(next_indices)
                        selected_local = sort_cd[:n_need]
                        next_indices.extend(feas_idx[front][selected_local].tolist())
                        break
            else:
                # 可行解不够，全都要
                next_indices.extend(feas_idx.tolist())
                n_remain = self.pop_size - len(next_indices)
                # 剩下的从不可行里选，按 CV 小的优先
                if len(infeas_idx) > 0:
                    sorted_infeas = infeas_idx[np.argsort(CV_all[infeas_idx])]
                    next_indices.extend(sorted_infeas[:n_remain].tolist())

            next_indices = np.array(next_indices, dtype=int)

            # ===================== Memory Update =====================
            # 计算哪些 offspring 成功进入了下一代
            # offspring 的索引在 X_all 中是 pop_size 到 2*pop_size-1
            # 简单的成功判定：只要子代比父代好（这里简化为子代存活即成功）
            # 更严格的 SHADE 更新通常基于 fitness improvement，但在 MO 中较难定义
            # 这里采用：如果 U[i] 进入了 next_population，则认为生成该 U[i] 的参数好

            # 这是一个近似：检查 next_indices 中有哪些属于 offspring (index >= pop_size)
            succ_mask = next_indices >= self.pop_size
            if np.any(succ_mask):
                succ_off_idx = next_indices[succ_mask] - self.pop_size  # 还原为 0~pop_size 索引

                # 计算改进量 (Weight)
                # 在 MO 中，可以用 CV 的减少量或与 PF 的距离来衡量
                # 这里简单化：所有存活子代权重均等 (或基于 CV 减少量)
                # 为了保持代码简洁，使用均等权重更新

                diff_CV = np.maximum(0, CV[succ_off_idx] - CV_off[succ_off_idx])
                # 如果是可行解之间的比较，CV diff 为 0，此时可以比较 sumF 距离 (Hint) 或保持默认
                weights = diff_CV + 1e-6
                weights /= np.sum(weights)

                scr = CRi[succ_off_idx]
                sf = Fi[succ_off_idx]

                # 更新 Memory (Lehmer Mean for F, Arithmetic for CR usually)
                self.mem_CR[self.k] = np.sum(weights * scr)
                self.mem_F[self.k] = np.sum(weights * (sf ** 2)) / (np.sum(weights * sf) + 1e-12)

                self.k = (self.k + 1) % self.H

                # 更新 Archive: 将被淘汰的**父代**较好的部分加入 Archive
                # 这是一个简化的 Archive 策略：随机存一部分落选者
                # 或者存活的子代替换掉的父代进入 Archive
                # 这里为了性能，仅随机添加少量被淘汰的劣质解作为多样性源（标准 SHADE 是存 inferior）
                # 实际上：Archive 应该存 X[i] (如果 U[i] 更好)
                # 鉴于向量化选择逻辑复杂，这里简化：
                # 只要子代存活，对应的父代就有资格进 Archive
                X_replaced = X[succ_off_idx]  # 被替换的父代
                for x_old in X_replaced:
                    if self.rng.random() < 0.1:  # 随机存入，防止无限增长
                        if len(self.archive) < self.pop_size:
                            self.archive.append(x_old)
                        else:
                            # 随机替换
                            ridx = self.rng.integers(0, len(self.archive))
                            self.archive[ridx] = x_old

            # ===================== Population Update =====================
            X = X_all[next_indices]
            F = F_all[next_indices]
            CV = CV_all[next_indices]

            # ===================== Linear Population Size Reduction =====================
            # LPSR (L-SHADE 特性)
            new_pop_size = int(round(self.n_init + (self.n_min - self.n_init) * progress))
            if new_pop_size < self.pop_size:
                # 削减种群：最差的移除
                # 排序标准同环境选择：Feas > Infeas, Feas by Rank+CD, Infeas by CV
                # 这里因为已经是排好序取的前 pop_size，直接截断尾部通常是可以的
                # 但由于上面的 next_indices 是无序 extend 的，所以最好重新排一下

                # 这里的 F, CV 是新的 pop
                current_feas = CV <= eps_select

                # 快速重排逻辑：
                # 为了简单且保持多样性，再次做一次 Rank + CD (代价稍高但值得)
                if np.sum(current_feas) > new_pop_size:
                    # 仅在可行解中筛选
                    f_feas_idx = np.where(current_feas)[0]
                    fronts = fast_nondominated_sort(F[f_feas_idx])
                    keep_idx = []
                    for front in fronts:
                        if len(keep_idx) + len(front) <= new_pop_size:
                            keep_idx.extend(f_feas_idx[front])
                        else:
                            # CD prune
                            sub_F = F[f_feas_idx[front]]
                            cd = calc_crowding_distance(sub_F)
                            srt = np.argsort(-cd)
                            take = new_pop_size - len(keep_idx)
                            keep_idx.extend(f_feas_idx[front][srt[:take]])
                            break
                    indices_to_keep = np.array(keep_idx, dtype=int)
                else:
                    # 可行解都要，不可行按 CV 排序
                    # 简单方法：利用 metrics 排序
                    # 实际上上面的 Environmental Selection 已经选出了最好的 self.pop_size 个
                    # 如果我们截断最后几个，可能截掉的是新加入的、排在 list 尾部的（可能是好的）
                    # 因此必须排序

                    # 统一排序分：Rank(0 for infeas) + CV
                    # 这种混合排序略繁琐，直接利用之前的逻辑：
                    # 简单粗暴：优先保留 CV 小的，CV 相同(可行)保留 sumF 接近 4/3 的（如果用hint）
                    # 或者：随机移除（LPSR有时候很简单）
                    # 最佳实践：剔除拥挤距离最小的（如果都可行），或 CV 最大的

                    # 实现：剔除 CV 最大的
                    rank_score = CV * 1e5
                    # 对于可行解，CV~0，加上拥挤距离的倒数作为惩罚
                    # 这里为了速度，仅削减 CV 最大的
                    survivor_idx = np.argsort(rank_score)[:new_pop_size]
                    indices_to_keep = survivor_idx

                X = X[indices_to_keep]
                F = F[indices_to_keep]
                CV = CV[indices_to_keep]
                self.pop_size = new_pop_size

            # ===================== Logging & Output =====================
            if gen % 10 == 0 or nfe >= self.max_nfe:
                # Metrics Calculation
                # 仅在可行解上计算
                real_feas = CV <= 1e-6
                feas_F = F[real_feas]

                if len(feas_F) > 0:
                    fronts = fast_nondominated_sort(feas_F)
                    ndF = feas_F[fronts[0]]
                    igd_val = igd(PF_ref, ndF)
                    hv_raw, nhv = hypervolume_metrics(ndF, ref_raw=self.hv_ref_raw, seed=self.seed + gen)
                else:
                    # 无可行解
                    igd_val = np.inf
                    hv_raw, nhv = 0.0, 0.0

                print(
                    f"NFE: {nfe:05d} | Pop: {self.pop_size:3d} | Eps: {eps_select:.1e} | "
                    f"IGD: {igd_val:.4f} | HV: {hv_raw:.4f} | Feas: {np.sum(real_feas)}"
                )

                history.append([nfe, igd_val, hv_raw, nhv, eps_select])

            # Pareto Snapshot
            if nfe >= next_snap:
                self.plot_pf_snapshot(F, CV, PF_ref, out_dir / f"pf_iter_{nfe}.png", eps=eps_select)
                next_snap += self.snap_interval

        # Save results
        df = pd.DataFrame(history, columns=["nfe", "igd", "hv", "nhv", "eps"])
        df.to_csv(out_dir / "history.csv", index=False)
        self.plot_curves(df, out_dir)
        self.plot_pf_snapshot(F, CV, PF_ref, out_dir / "final_pf.png", eps=1e-6)
        print("Optimization Finished.")
        return df

    def plot_curves(self, df, out_dir: Path):
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.plot(df["nfe"], df["igd"], 'r-', label="IGD")
        plt.yscale('log')
        plt.title("Convergence (IGD)")
        plt.xlabel("NFE")
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.plot(df["nfe"], df["hv"], 'b-', label="HV")
        plt.title("Diversity (HV)")
        plt.xlabel("NFE")
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(out_dir / "metrics.png", dpi=150)
        plt.close()

    def plot_pf_snapshot(self, F, CV, PF_ref, save_path: Path, eps=1e-6):
        from mpl_toolkits.mplot3d import Axes3D

        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")

        # Plot Reference
        ax.scatter(PF_ref[:, 0], PF_ref[:, 1], PF_ref[:, 2], c="gray", alpha=0.1, s=5, label="PF Ref")

        # Plot Population
        is_feas = CV <= eps
        if np.any(is_feas):
            ax.scatter(F[is_feas, 0], F[is_feas, 1], F[is_feas, 2], c="red", s=20, label="Feasible")

        if np.any(~is_feas):
            ax.scatter(F[~is_feas, 0], F[~is_feas, 1], F[~is_feas, 2], c="blue", alpha=0.3, s=10, label="Infeasible")

        ax.set_title(f"PF Snapshot (NFE={self.pop_size})")
        plt.savefig(save_path, dpi=150)
        plt.close()


import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def plot_final_pareto_front(F, prob, title="Final Pareto Front (100k NFE)"):
    """
    F: 最终种群的目标函数值 (N, 3)
    prob: 问题实例，用于获取参考点
    """
    # 1. 生成参考 PF (理论上的均匀面)
    # DC2-DTLZ1 的 PF 位于 f1+f2+f3 = 4/3 上
    ref_points = prob.get_pf(n_points=3000)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制理论参考面 (淡蓝色散点，背景感)
    ax.scatter(ref_points[:, 0], ref_points[:, 1], ref_points[:, 2],
               c='#00BFFF', alpha=0.1, s=2, label='Theoretical PF (sum=4/3)')

    # 绘制算法求得的最终解 (红色，实心点)
    # 假设 F 是你最后一代的可行解
    ax.scatter(F[:, 0], F[:, 1], F[:, 2],
               c='crimson', s=30, edgecolors='black', linewidth=0.5,
               alpha=1.0, label='Optimized Solutions (Gemini-LSHADE)')

    # 设置视角 (这个角度通常能看清 DTLZ1 的三角平面)
    ax.view_init(elev=30, azim=45)

    # 标签与格式化
    ax.set_xlabel('$f_1$', fontsize=12)
    ax.set_ylabel('$f_2$', fontsize=12)
    ax.set_zlabel('$f_3$', fontsize=12)
    ax.set_title(title, fontsize=14)

    # 强制坐标轴范围（根据 sum=4/3，目标值不会超过 1.5）
    ax.set_xlim([0, 1.5])
    ax.set_ylim([0, 1.5])
    ax.set_zlim([0, 1.5])

    ax.legend(loc='upper right')

    # 美化阴影面板
    ax.xaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))

    plt.tight_layout()
    plt.show()


# --- 使用示例 ---
# 在你原始优化代码的末尾添加：
# plot_final_pareto_front(F, opt.prob)

if __name__ == "__main__":
    # 运行优化器
    opt = HybridLSHADEOptimizerV4(
        DC2_DTLZ1(),
        max_nfe=100000,
        seed=42,
        snap_interval=10000,
        use_problem_hint=True  # 保持为 True 以利用 sum(F)=4/3 结构
    )
    opt.run(out_dir="./output_hybrid_opt")
   