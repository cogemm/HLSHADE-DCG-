
import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ===================== Problem: DC2-DTLZ1 (3 objectives) =====================
class DC2_DTLZ1:
    def __init__(self, dim: int = 10, n_obj: int = 3):
        self.dim = dim
        self.n_obj = n_obj

    def bounds(self):
        xl = np.zeros(self.dim, dtype=np.float32)
        xu = np.ones(self.dim, dtype=np.float32)
        return xl, xu

    def evaluate(self, X):
        """
        Returns
          F:  (N,3) objectives
          CV: (N,)  constraint violation >= 0
          G:  (N,1) raw constraint value
        """
        X = np.asarray(X, dtype=np.float32)
        N = X.shape[0]
        M = self.n_obj

        # DTLZ1 g function
        g = 100 * (
            (self.dim - M + 1)
            + np.sum(
                (X[:, M - 1:] - 0.5) ** 2
                - np.cos(20 * np.pi * (X[:, M - 1:] - 0.5)),
                axis=1,
            )
        )

        f = np.zeros((N, M), dtype=np.float32)
        f[:, 0] = 0.5 * (1 + g) * X[:, 0] * X[:, 1]
        f[:, 1] = 0.5 * (1 + g) * X[:, 0] * (1 - X[:, 1])
        f[:, 2] = 0.5 * (1 + g) * (1 - X[:, 0])

        # DC2 constraint: |sum(f) - 4/3| <= band
        sumF = np.sum(f, axis=1)
        band = 1e-3
        g1 = np.abs(sumF - 4.0 / 3.0) - band

        CV = np.maximum(g1, 0.0).astype(np.float32)
        G = np.vstack([g1]).T.astype(np.float32)
        return f, CV, G

    def get_pf(self, n_points: int = 4000):
        # Reference PF on the simplex sum(f)=4/3
        rng = np.random.default_rng(0)
        X_samples = rng.dirichlet(np.ones(3), n_points).astype(np.float32)
        F = X_samples * (4.0 / 3.0)
        return F

    def hv_ref_upper_bound(self):
        return np.array([2.0, 2.0, 2.0], dtype=np.float64)


# ===================== Metrics and Sorting =====================
def igd(PF_ref, F):
    PF_ref = np.asarray(PF_ref, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    if len(F) == 0:
        return np.inf
    try:
        from scipy.spatial.distance import cdist
        d = cdist(PF_ref, F)
        return float(np.mean(np.min(d, axis=1)))
    except ImportError:
        d = np.sqrt(((PF_ref[:, None, :] - F[None, :, :]) ** 2).sum(axis=2))
        return float(np.mean(np.min(d, axis=1)))


def fast_nondominated_sort(F):
    F = np.asarray(F, dtype=np.float64)
    N = F.shape[0]
    dominate_count = np.zeros(N, dtype=int)
    dominated = [[] for _ in range(N)]
    fronts = [[]]

    for i in range(N):
        for j in range(i + 1, N):
            if np.all(F[i] <= F[j]) and np.any(F[i] < F[j]):
                dominated[i].append(j)
                dominate_count[j] += 1
            elif np.all(F[j] <= F[i]) and np.any(F[j] < F[i]):
                dominated[j].append(i)
                dominate_count[i] += 1

    for i in range(N):
        if dominate_count[i] == 0:
            fronts[0].append(i)

    k = 0
    while len(fronts[k]) > 0:
        next_front = []
        for p in fronts[k]:
            for q in dominated[p]:
                dominate_count[q] -= 1
                if dominate_count[q] == 0:
                    next_front.append(q)
        k += 1
        if len(next_front) > 0:
            fronts.append(next_front)
        else:
            break
    return fronts


def calc_crowding_distance(F):
    F = np.asarray(F, dtype=np.float64)
    N, M = F.shape
    dist = np.zeros(N)
    if N <= 2:
        return np.full(N, np.inf)
    for m in range(M):
        idx = np.argsort(F[:, m])
        dist[idx[0]] = np.inf
        dist[idx[-1]] = np.inf
        f_min = F[idx[0], m]
        f_max = F[idx[-1], m]
        if f_max - f_min <= 1e-10:
            continue
        norm = f_max - f_min
        dist[idx[1:-1]] += (F[idx[2:], m] - F[idx[:-2], m]) / norm
    return dist


def hypervolume_metrics(F, ref_raw, mc_samples=10000, seed=0):
    if F is None or len(F) == 0:
        return 0.0, 0.0

    F = np.asarray(F, dtype=np.float64)
    ref_raw = np.asarray(ref_raw, dtype=np.float64)

    mask = np.all(F <= ref_raw, axis=1)
    F = F[mask]
    if len(F) == 0:
        return 0.0, 0.0

    fronts = fast_nondominated_sort(F)
    if not fronts or not fronts[0]:
        return 0.0, 0.0
    F_nd = F[fronts[0]]

    try:
        import pygmo as pg
        hv_algo = pg.hypervolume(F_nd)
        hv_raw = hv_algo.compute(ref_raw)

        ideal = np.min(F_nd, axis=0)
        nadir = ref_raw
        diff = nadir - ideal
        diff[diff < 1e-6] = 1.0
        F_norm = (F_nd - ideal) / diff
        hv_algo_norm = pg.hypervolume(F_norm)
        nhv = hv_algo_norm.compute(np.ones_like(ref_raw))
        return float(hv_raw), float(nhv)
    except Exception:
        pass

    rng = np.random.default_rng(seed)
    mins = np.min(F_nd, axis=0)
    samples = rng.uniform(mins, ref_raw, size=(mc_samples, F_nd.shape[1]))
    dominated = np.any(np.all(F_nd[:, None, :] <= samples[None, :, :], axis=2), axis=0)
    ratio = float(np.mean(dominated))
    total_vol = float(np.prod(ref_raw - mins))
    hv_val = ratio * total_vol
    return float(hv_val), float(ratio)


# ===================== Ablation config =====================
@dataclass
class AblationConfig:
    name: str = "V0_full"
    use_problem_hint: bool = True
    eps_mode: str = "schedule"         # schedule | strict | fixed
    eps_fixed: float = 1e-2            # used when eps_mode == fixed
    use_lpsr: bool = True
    use_poly_mutation: bool = True
    use_archive: bool = True
    selection_mode: str = "nsga2"      # nsga2 | cv_only
    max_nfe: int = 100000
    snap_interval: int = 10000
    n_init: int = 200
    n_min: int = 80
    H: int = 6


# ===================== Optimizer =====================
class HybridLSHADEOptimizerAblation:
    def __init__(self, problem: DC2_DTLZ1, cfg: AblationConfig, seed: int = 42):
        self.prob = problem
        self.cfg = cfg
        self.max_nfe = int(cfg.max_nfe)
        self.seed = int(seed)
        self.snap_interval = int(cfg.snap_interval)

        self.n_init = int(cfg.n_init)
        self.n_min = int(cfg.n_min)
        self.pop_size = self.n_init

        self.H = int(cfg.H)
        self.mem_F = np.full(self.H, 0.5, dtype=np.float32)
        self.mem_CR = np.full(self.H, 0.8, dtype=np.float32)
        self.k = 0
        self.archive = []
        self.rng = np.random.default_rng(self.seed)

        self.hv_ref_raw = self.prob.hv_ref_upper_bound()

    def polynomial_mutation(self, X, eta_m=20, prob=None):
        if prob is None:
            prob = 1.0 / self.prob.dim
        X_mut = X.copy()
        N, D = X.shape
        xl, xu = self.prob.bounds()
        mask = self.rng.random((N, D)) < prob
        if np.sum(mask) == 0:
            return X_mut
        val = X[mask]
        lb = np.tile(xl, (N, 1))[mask]
        ub = np.tile(xu, (N, 1))[mask]
        r = self.rng.random(len(val))
        delta1 = (val - lb) / (ub - lb + 1e-10)
        delta2 = (ub - val) / (ub - lb + 1e-10)
        mut_pow = 1.0 / (eta_m + 1.0)
        deltaq = np.zeros_like(val)
        m1 = r < 0.5
        xy1 = 1.0 - delta1[m1]
        val1 = 2.0 * r[m1] + (1.0 - 2.0 * r[m1]) * (xy1 ** (eta_m + 1.0))
        deltaq[m1] = (val1 ** mut_pow) - 1.0
        m2 = ~m1
        xy2 = 1.0 - delta2[m2]
        val2 = 2.0 * (1.0 - r[m2]) + 2.0 * (r[m2] - 0.5) * (xy2 ** (eta_m + 1.0))
        deltaq[m2] = 1.0 - (val2 ** mut_pow)
        val_mut = val + deltaq * (ub - lb)
        val_mut = np.clip(val_mut, lb, ub)
        X_mut[mask] = val_mut
        return X_mut

    def _eps_select(self, progress: float) -> float:
        if self.cfg.eps_mode == "schedule":
            return float(0.5 * (1 - progress) ** 4 + 1e-6)
        if self.cfg.eps_mode == "strict":
            return 1e-6
        if self.cfg.eps_mode == "fixed":
            return float(self.cfg.eps_fixed)
        raise ValueError(f"Unknown eps_mode {self.cfg.eps_mode}")

    def run(self, out_dir: Path):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(asdict(self.cfg) | {"seed": self.seed}, f, indent=2)

        PF_ref = self.prob.get_pf(2000)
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
            eps_select = self._eps_select(progress)

            idxs_r = self.rng.integers(0, self.H, self.pop_size)

            Fi = self.mem_F[idxs_r] + 0.1 * self.rng.standard_cauchy(self.pop_size)
            while np.any(Fi <= 0):
                bad = Fi <= 0
                Fi[bad] = self.mem_F[idxs_r[bad]] + 0.1 * self.rng.standard_cauchy(np.sum(bad))
            Fi = np.clip(Fi, 0.0, 1.0)

            CRi = self.rng.normal(self.mem_CR[idxs_r], 0.1)
            CRi = np.clip(CRi, 0.0, 1.0)

            sumF = np.sum(F, axis=1)
            if self.cfg.use_problem_hint:
                fitness_sort = np.argsort(CV * 1e4 + np.abs(sumF - sumF_best))
            else:
                fitness_sort = np.argsort(CV)

            p_best_rate = max(0.05, 0.2 * (1 - progress))
            p_best_num = max(2, int(p_best_rate * self.pop_size))
            top_p_indices = fitness_sort[:p_best_num]

            idxs_pbest = self.rng.choice(top_p_indices, self.pop_size)
            X_pbest = X[idxs_pbest]

            idxs_r1 = self.rng.integers(0, self.pop_size, self.pop_size)
            collision = (idxs_r1 == np.arange(self.pop_size))
            if np.any(collision):
                idxs_r1[collision] = self.rng.integers(0, self.pop_size, np.sum(collision))
            X_r1 = X[idxs_r1]

            if self.cfg.use_archive and len(self.archive) > 0:
                X_arch = np.array(self.archive, dtype=np.float32)
                X_comb = np.vstack([X, X_arch])
            else:
                X_comb = X

            idxs_r2 = self.rng.integers(0, len(X_comb), self.pop_size)
            X_r2 = X_comb[idxs_r2]

            F_vec = Fi[:, None]
            V = X + F_vec * (X_pbest - X) + F_vec * (X_r1 - X_r2)

            mask_rand = self.rng.random((self.pop_size, self.prob.dim)) < CRi[:, None]
            j_rand = self.rng.integers(0, self.prob.dim, self.pop_size)
            mask_rand[np.arange(self.pop_size), j_rand] = True
            U = np.where(mask_rand, V, X)
            U = np.clip(U, xl, xu)

            if self.cfg.use_poly_mutation:
                U = self.polynomial_mutation(U, eta_m=20, prob=1.0 / self.prob.dim)
                U = np.clip(U, xl, xu).astype(np.float32)

            F_off, CV_off, _ = self.prob.evaluate(U)
            nfe += self.pop_size

            X_all = np.vstack([X, U])
            F_all = np.vstack([F, F_off])
            CV_all = np.hstack([CV, CV_off])
            indices = np.arange(len(X_all))

            # Environmental selection
            is_feas = CV_all <= eps_select
            feas_idx = indices[is_feas]
            infeas_idx = indices[~is_feas]

            next_indices = []

            if len(feas_idx) >= self.pop_size:
                if self.cfg.selection_mode == "cv_only":
                    # Even within feas set, rank by CV then hint
                    F_feas = F_all[feas_idx]
                    sumF_feas = np.sum(F_feas, axis=1)
                    score = CV_all[feas_idx]
                    if self.cfg.use_problem_hint:
                        score = score * 1e4 + np.abs(sumF_feas - sumF_best)
                    order = np.argsort(score)
                    next_indices = feas_idx[order[: self.pop_size]].tolist()
                else:
                    F_feas = F_all[feas_idx]
                    fronts = fast_nondominated_sort(F_feas)
                    for front in fronts:
                        if len(next_indices) + len(front) <= self.pop_size:
                            next_indices.extend(feas_idx[front].tolist())
                        else:
                            curr_F = F_feas[front]
                            cd = calc_crowding_distance(curr_F)
                            sort_cd = np.argsort(-cd)
                            n_need = self.pop_size - len(next_indices)
                            selected_local = sort_cd[:n_need]
                            next_indices.extend(feas_idx[front][selected_local].tolist())
                            break
            else:
                next_indices.extend(feas_idx.tolist())
                n_remain = self.pop_size - len(next_indices)
                if len(infeas_idx) > 0:
                    sorted_infeas = infeas_idx[np.argsort(CV_all[infeas_idx])]
                    next_indices.extend(sorted_infeas[:n_remain].tolist())

            next_indices = np.asarray(next_indices, dtype=int)

            # Memory update and archive update
            succ_mask = next_indices >= self.pop_size
            if np.any(succ_mask):
                succ_off_idx = next_indices[succ_mask] - self.pop_size
                diff_CV = np.maximum(0, CV[succ_off_idx] - CV_off[succ_off_idx])
                weights = diff_CV + 1e-6
                weights /= np.sum(weights)

                scr = CRi[succ_off_idx]
                sf = Fi[succ_off_idx]
                self.mem_CR[self.k] = np.sum(weights * scr)
                self.mem_F[self.k] = np.sum(weights * (sf ** 2)) / (np.sum(weights * sf) + 1e-12)
                self.k = (self.k + 1) % self.H

                if self.cfg.use_archive:
                    X_replaced = X[succ_off_idx]
                    for x_old in X_replaced:
                        if self.rng.random() < 0.1:
                            if len(self.archive) < self.pop_size:
                                self.archive.append(x_old)
                            else:
                                ridx = self.rng.integers(0, len(self.archive))
                                self.archive[ridx] = x_old

            X = X_all[next_indices]
            F = F_all[next_indices]
            CV = CV_all[next_indices]

            # Linear population size reduction
            if self.cfg.use_lpsr:
                new_pop_size = int(round(self.n_init + (self.n_min - self.n_init) * progress))
                if new_pop_size < self.pop_size:
                    # Reapply a simple truncation criterion to keep diversity
                    current_feas = CV <= eps_select
                    if np.sum(current_feas) > new_pop_size and self.cfg.selection_mode != "cv_only":
                        f_feas_idx = np.where(current_feas)[0]
                        fronts = fast_nondominated_sort(F[f_feas_idx])
                        keep_idx = []
                        for front in fronts:
                            if len(keep_idx) + len(front) <= new_pop_size:
                                keep_idx.extend(f_feas_idx[front])
                            else:
                                sub_F = F[f_feas_idx[front]]
                                cd = calc_crowding_distance(sub_F)
                                srt = np.argsort(-cd)
                                take = new_pop_size - len(keep_idx)
                                keep_idx.extend(f_feas_idx[front][srt[:take]])
                                break
                        indices_to_keep = np.asarray(keep_idx, dtype=int)
                    else:
                        score = CV * 1e5
                        if self.cfg.use_problem_hint:
                            score = score + np.abs(np.sum(F, axis=1) - sumF_best)
                        indices_to_keep = np.argsort(score)[:new_pop_size]
                    X = X[indices_to_keep]
                    F = F[indices_to_keep]
                    CV = CV[indices_to_keep]
                    self.pop_size = new_pop_size

            # Logging
            if gen % 10 == 0 or nfe >= self.max_nfe:
                real_feas = CV <= 1e-6
                feas_F = F[real_feas]
                if len(feas_F) > 0:
                    fronts = fast_nondominated_sort(feas_F)
                    ndF = feas_F[fronts[0]]
                    igd_val = igd(PF_ref, ndF)
                    hv_raw, nhv = hypervolume_metrics(ndF, ref_raw=self.hv_ref_raw, seed=self.seed + gen)
                else:
                    igd_val = np.inf
                    hv_raw, nhv = 0.0, 0.0
                history.append([nfe, igd_val, hv_raw, nhv, eps_select, int(np.sum(real_feas)), int(self.pop_size)])

            if nfe >= next_snap:
                self.plot_pf_snapshot(F, CV, PF_ref, out_dir / f"pf_iter_{nfe}.png", eps=eps_select, nfe=nfe)
                next_snap += self.snap_interval

        df = pd.DataFrame(history, columns=["nfe", "igd", "hv", "nhv", "eps", "feas_count", "pop_size"])
        df.to_csv(out_dir / "history.csv", index=False)
        self.plot_curves(df, out_dir)
        self.plot_pf_snapshot(F, CV, PF_ref, out_dir / "final_pf.png", eps=1e-6, nfe=nfe)

        return df

    def plot_curves(self, df, out_dir: Path):
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.plot(df["nfe"], df["igd"], "r-")
        plt.yscale("log")
        plt.title("Convergence IGD")
        plt.xlabel("NFE")
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.plot(df["nfe"], df["hv"], "b-")
        plt.title("Diversity HV")
        plt.xlabel("NFE")
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(out_dir / "metrics.png", dpi=150)
        plt.close()

    def plot_pf_snapshot(self, F, CV, PF_ref, save_path: Path, eps: float = 1e-6, nfe: int = 0):
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(PF_ref[:, 0], PF_ref[:, 1], PF_ref[:, 2], c="gray", alpha=0.1, s=5, label="PF Ref")
        is_feas = CV <= eps
        if np.any(is_feas):
            ax.scatter(F[is_feas, 0], F[is_feas, 1], F[is_feas, 2], c="red", s=18, label="Feasible")
        if np.any(~is_feas):
            ax.scatter(F[~is_feas, 0], F[~is_feas, 1], F[~is_feas, 2], c="blue", alpha=0.3, s=10, label="Infeasible")
        ax.set_xlabel("f1")
        ax.set_ylabel("f2")
        ax.set_zlabel("f3")
        ax.set_title(f"PF Snapshot at NFE {nfe}  Pop {self.pop_size}")
        ax.legend(loc="best")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()


# ===================== Ablation runner =====================
def summarize_history(df: pd.DataFrame) -> dict:
    # First finite IGD
    finite = np.isfinite(df["igd"].to_numpy())
    first_feas_nfe = int(df.loc[finite, "nfe"].iloc[0]) if finite.any() else -1

    # Final
    last = df.iloc[-1]
    return {
        "first_feasible_nfe": first_feas_nfe,
        "final_igd": float(last["igd"]) if np.isfinite(last["igd"]) else np.inf,
        "final_hv": float(last["hv"]),
        "final_nhv": float(last["nhv"]),
        "final_feas_count": int(last["feas_count"]),
        "final_pop_size": int(last["pop_size"]),
    }


def get_default_variants(max_nfe: int, snap_interval: int) -> list[AblationConfig]:
    return [
        AblationConfig(name="V0_full", use_problem_hint=True, eps_mode="schedule",
                       use_lpsr=True, use_poly_mutation=True, use_archive=True, selection_mode="nsga2",
                       max_nfe=max_nfe, snap_interval=snap_interval),
        AblationConfig(name="V1_no_dcg", use_problem_hint=False, eps_mode="schedule",
                       use_lpsr=True, use_poly_mutation=True, use_archive=True, selection_mode="nsga2",
                       max_nfe=max_nfe, snap_interval=snap_interval),
        AblationConfig(name="V2_no_eps_strict", use_problem_hint=True, eps_mode="strict",
                       use_lpsr=True, use_poly_mutation=True, use_archive=True, selection_mode="nsga2",
                       max_nfe=max_nfe, snap_interval=snap_interval),
        AblationConfig(name="V3_fixed_eps_1e2", use_problem_hint=True, eps_mode="fixed", eps_fixed=1e-2,
                       use_lpsr=True, use_poly_mutation=True, use_archive=True, selection_mode="nsga2",
                       max_nfe=max_nfe, snap_interval=snap_interval),
        AblationConfig(name="V4_no_lpsr", use_problem_hint=True, eps_mode="schedule",
                       use_lpsr=False, use_poly_mutation=True, use_archive=True, selection_mode="nsga2",
                       max_nfe=max_nfe, snap_interval=snap_interval),
        AblationConfig(name="V5_no_poly_mut", use_problem_hint=True, eps_mode="schedule",
                       use_lpsr=True, use_poly_mutation=False, use_archive=True, selection_mode="nsga2",
                       max_nfe=max_nfe, snap_interval=snap_interval),
        AblationConfig(name="V6_no_archive", use_problem_hint=True, eps_mode="schedule",
                       use_lpsr=True, use_poly_mutation=True, use_archive=False, selection_mode="nsga2",
                       max_nfe=max_nfe, snap_interval=snap_interval),
        AblationConfig(name="V7_cv_only_selection", use_problem_hint=True, eps_mode="schedule",
                       use_lpsr=True, use_poly_mutation=True, use_archive=True, selection_mode="cv_only",
                       max_nfe=max_nfe, snap_interval=snap_interval),
    ]


def main():
    parser = argparse.ArgumentParser(description="Ablation study runner for Hybrid LSHADE on DC2-DTLZ1.")
    parser.add_argument("--out", type=str, default="./output_ablation", help="Output directory root.")
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46,47,48,49,50,51",
                        help="Comma-separated seeds, or a single integer.")
    parser.add_argument("--max_nfe", type=int, default=100000, help="Max function evaluations per run.")
    parser.add_argument("--snap_interval", type=int, default=10000, help="Snapshot interval.")
    parser.add_argument("--variants", type=str, default="default",
                        help="default, or path to a JSON list of AblationConfig dicts.")
    args = parser.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    seeds = [int(s.strip()) for s in str(args.seeds).split(",") if s.strip() != ""]
    if args.variants == "default":
        variants = get_default_variants(max_nfe=args.max_nfe, snap_interval=args.snap_interval)
    else:
        cfg_list = json.loads(Path(args.variants).read_text(encoding="utf-8"))
        variants = [AblationConfig(**c) for c in cfg_list]
        for v in variants:
            v.max_nfe = args.max_nfe
            v.snap_interval = args.snap_interval

    prob = DC2_DTLZ1()

    rows = []
    for cfg in variants:
        for seed in seeds:
            run_dir = out_root / cfg.name / f"seed_{seed}"
            opt = HybridLSHADEOptimizerAblation(prob, cfg, seed=seed)
            df = opt.run(run_dir)
            summary = summarize_history(df)
            rows.append({"variant": cfg.name, "seed": seed, **summary})

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_root / "ablation_summary.csv", index=False)

    # Aggregate by variant
    agg = summary_df.groupby("variant").agg(
        runs=("seed", "count"),
        success_rate=("first_feasible_nfe", lambda x: float(np.mean(np.array(x) > 0))),
        mean_first_feasible=("first_feasible_nfe", "mean"),
        std_first_feasible=("first_feasible_nfe", "std"),
        median_final_igd=("final_igd", "median"),
        median_final_hv=("final_hv", "median"),
    ).reset_index()
    agg.to_csv(out_root / "ablation_summary_by_variant.csv", index=False)

    print("Ablation study finished.")
    print(f"Saved: {out_root / 'ablation_summary.csv'}")
    print(f"Saved: {out_root / 'ablation_summary_by_variant.csv'}")


if __name__ == "__main__":
    main()
