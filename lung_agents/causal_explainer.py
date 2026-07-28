"""CIExplainer-style causal attribution over STRUCTURED_FACTS.

Faithful to Caldas et al. (CIExplainer) intervene–observe–aggregate:

  1. Control outcome  Y_c = f(scaffold)          (Stage-I frozen Φ)
  2. Treatment        replace feature i with a ~ sampler
  3. Individual CE    τ(a) = Y_t − Y_c
  4. Feature CE       τ̂_i = max{|τ_1|,…,|τ_B|} with signed τ of that max
                      (paper default B=10, aggregation=max)
  5. Node CE          CE_node = max_i |CE_i|  (soft_signs / absences groups)
  6. Explanation      top-ℓ fields by |CE|

Outcome score Y is expected severity under Stage-I class probabilities::

    Y = Σ_c P(c|x) · sev(c),   sev(AIS)=1, MIA=2, IAC=3

Intervention constructors (paper Appendix B):

  * binary        — flip 0↔1
  * categorical   — Laplace-smoothed marginal, resample ≠ original
  * continuous    — GMM fit on train marginal; drop component owning x_obs;
                    sample from remaining mixture

Falls back to hard-label severity if the Stage-I joblib is missing.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

import numpy as np

from lung_agents.labels import ALL_LABELS, LABEL_TO_SEVERITY
from lung_agents.scaffold import Density, DecisionDriver, StructuredNoduleScaffold, morphology_lean_part_solid

# ── constants ───────────────────────────────────────────────────────────

_DENSITY_LEVELS: tuple[Density, ...] = (
    "pure_ground_glass",
    "part_solid",
    "solid",
)

_SOFT_VOCAB: tuple[str, ...] = (
    "spiculation",
    "lobulation",
    "pleural_indentation",
    "vascular_convergence",
    "air_bronchogram",
    "fibrous_cord_extension",
    "cavity",
)

_ABSENCE_VOCAB: tuple[str, ...] = (
    "no_air_bronchogram",
    "no_cavity",
    "smooth_sharp_interface",
    "no_adjacent_changes",
)

_SOFT_CLEAR = "__clear_all_soft_signs__"
_ABSENCE_CLEAR = "__clear_all_absences__"

AggName = Literal["max", "mean"]

DEFAULT_B = 10
DEFAULT_TOP_L = 5
DEFAULT_GMM_COMPONENTS = 3
DEFAULT_LAPLACE_ALPHA = 1.0


# ── data classes ────────────────────────────────────────────────────────


@dataclass
class CausalEffect:
    """One feature / node causal effect (paper CE for x_{w,i} or CE_node)."""

    field: str
    intervention: str
    baseline_label: str | None
    counterfactual_label: str | None
    tau: float  # signed CE used for ranking (from max-|τ| sample)
    abs_tau: float
    note: str = ""
    # CIExplainer bookkeeping
    y_c: float | None = None
    y_t: float | None = None
    n_samples: int = 0
    sample_taus: list[float] = field(default_factory=list)
    aggregation: str = "max"
    feature_type: str = ""  # binary | categorical | continuous | node

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CausalAttribution:
    """Full attribution result for one case (CIExplainer analogue of G_EXP)."""

    case_id: str
    baseline_label: str | None
    predicted_label: str | None
    effects: list[CausalEffect] = field(default_factory=list)
    top_drivers: list[DecisionDriver] = field(default_factory=list)
    soft_sign_overcall_risk: bool = False
    notes: list[str] = field(default_factory=list)
    method: str = "ciexplainer"
    y_c: float | None = None

    def to_prompt_block(self, max_drivers: int = 5) -> str:
        lines = [
            "[CAUSAL_DRIVERS — CIExplainer intervene/observe/aggregate]",
            "τ = Y_t − Y_c on expected severity (AIS=1 < MIA=2 < IAC=3);",
            f"per-feature τ̂ = {self.method} over B counterfactual draws;",
            "node CE = max_i |CE_i|. Prefer high-|τ| fields over correlational soft signs.",
            "",
            f"  case_id: {self.case_id}",
            f"  Y_c (expected severity): "
            f"{self.y_c if self.y_c is not None else 'n/a'}",
            f"  rule_baseline: {self.baseline_label or 'inconclusive'}",
            f"  predicted_label: {self.predicted_label or 'n/a'}",
        ]
        if self.soft_sign_overcall_risk:
            lines.append(
                "  WARNING: soft_sign_overcall_risk=True — density is "
                "pure_ground_glass; soft signs must NOT upgrade to IAC."
            )
        lines.append("")
        lines.append("  Top causal drivers:")
        for i, d in enumerate(self.top_drivers[:max_drivers], 1):
            lines.append(
                f"    {i}. field={d.field}, value={d.value}, "
                f"rule={d.rule}, note={d.note}"
            )
        if self.effects:
            lines.append("")
            lines.append("  Strongest interventions (|τ|):")
            for e in sorted(self.effects, key=lambda x: -x.abs_tau)[:max_drivers]:
                if e.abs_tau <= 0:
                    continue
                lines.append(
                    f"    - {e.field} → {e.intervention}: "
                    f"τ={e.tau:+.3f} "
                    f"(Y {e.y_c:.3f}→{e.y_t:.3f}; "
                    f"{e.baseline_label} → {e.counterfactual_label}; "
                    f"B={e.n_samples})"
                    if e.y_c is not None and e.y_t is not None
                    else (
                        f"    - {e.field} → {e.intervention}: "
                        f"τ={e.tau:+.3f} "
                        f"({e.baseline_label} → {e.counterfactual_label})"
                    )
                )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "baseline_label": self.baseline_label,
            "predicted_label": self.predicted_label,
            "method": self.method,
            "y_c": self.y_c,
            "effects": [e.to_dict() for e in self.effects],
            "top_drivers": [d.to_dict() for d in self.top_drivers],
            "soft_sign_overcall_risk": self.soft_sign_overcall_risk,
            "notes": list(self.notes),
        }


# ── outcome model Φ (frozen Stage-I) ────────────────────────────────────


def _severity(label: str | None) -> float:
    if label is None:
        return 2.5
    return float(LABEL_TO_SEVERITY.get(label, 2))


def _predict_label(scaffold: StructuredNoduleScaffold) -> str | None:
    """Hard class from Stage-I (or hand-rule fallback)."""
    # When scaffold label-prior is disabled (ablation), do not call the
    # frozen Stage-I classifier anywhere in the causal pathway.
    if getattr(scaffold, "allow_label_prior", True):
        try:
            from lung_agents.stage1_classifier import predict_scaffold

            tmp = deepcopy(scaffold)
            tmp.stage1_label = None
            pred = predict_scaffold(tmp)
            if pred is not None:
                return pred.label
        except Exception:
            pass

    dens = scaffold.density
    if dens == "pure_ground_glass":
        invasive = {
            "spiculation",
            "lobulation",
            "pleural_indentation",
            "vascular_convergence",
        }
        if len(set(scaffold.soft_signs) & invasive) >= 2:
            return "MIA"
        return "AIS"
    if dens == "solid":
        return "IAC"
    if dens == "part_solid":
        return morphology_lean_part_solid(scaffold)
    return None


def outcome_score(scaffold: StructuredNoduleScaffold) -> tuple[float, str | None]:
    """Y = E[sev | x] under frozen Stage-I; also return argmax label.

    Returns
    -------
    (y, label)
        Continuous prediction score and hard label.
    """
    # When scaffold label-prior is disabled (ablation), do not call the
    # frozen Stage-I classifier anywhere in the causal pathway.
    if getattr(scaffold, "allow_label_prior", True):
        try:
            from lung_agents.stage1_classifier import predict_scaffold

            tmp = deepcopy(scaffold)
            tmp.stage1_label = None
            pred = predict_scaffold(tmp)
            if pred is not None and pred.proba:
                y = sum(
                    float(pred.proba.get(c, 0.0)) * float(LABEL_TO_SEVERITY[c])
                    for c in ALL_LABELS
                )
                return y, pred.label
        except Exception:
            pass
    lab = _predict_label(scaffold)
    return _severity(lab), lab


# ── train marginals (for categorical / GMM) ─────────────────────────────


@dataclass
class FeatureMarginals:
    """Empirical intervention distributions fitted on train scaffolds."""

    density_counts: dict[str, float] = field(
        default_factory=lambda: {d: 1.0 for d in _DENSITY_LEVELS}
    )
    soft_sign_rate: dict[str, float] = field(
        default_factory=lambda: {s: 0.3 for s in _SOFT_VOCAB}
    )
    absence_rate: dict[str, float] = field(
        default_factory=lambda: {a: 0.3 for a in _ABSENCE_VOCAB}
    )
    mask_frac_values: np.ndarray | None = None
    mask_gap_values: np.ndarray | None = None


_MARGINAL_CACHE: FeatureMarginals | None = None


def _default_marginals() -> FeatureMarginals:
    # Weak clinical priors when train JSONL is unavailable.
    return FeatureMarginals(
        density_counts={
            "pure_ground_glass": 3.0,
            "part_solid": 4.0,
            "solid": 2.0,
        },
        soft_sign_rate={s: 0.25 for s in _SOFT_VOCAB},
        absence_rate={a: 0.35 for a in _ABSENCE_VOCAB},
        mask_frac_values=np.array(
            [0.0, 0.0, 0.05, 0.1, 0.15, 0.2, 0.35, 0.5, 0.7, 0.9],
            dtype=np.float64,
        ),
        mask_gap_values=np.array(
            [0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 55.0, 70.0],
            dtype=np.float64,
        ),
    )


def fit_marginals_from_jsonl(
    jsonl: str | Path,
    *,
    images_dir: str | Path | None = None,
    masks_dir: str | Path | None = None,
    limit: int | None = None,
) -> FeatureMarginals:
    """Fit Laplace / GMM support from a JSONL of reports (+ optional masks)."""
    from lung_agents.scaffold import (
        parse_absences,
        parse_density_from_text,
        parse_soft_signs,
        probe_mask_solid_core,
    )

    path = Path(jsonl)
    dens_c: dict[str, float] = {d: DEFAULT_LAPLACE_ALPHA for d in _DENSITY_LEVELS}
    soft_c = {s: 0.0 for s in _SOFT_VOCAB}
    abs_c = {a: 0.0 for a in _ABSENCE_VOCAB}
    n = 0
    fracs: list[float] = []
    gaps: list[float] = []

    with path.open(encoding="utf-8") as f:
        for line in f:
            if limit is not None and n >= limit:
                break
            line = line.strip()
            if not line:
                continue
            import json

            row = json.loads(line)
            report = str(row.get("report") or row.get("text") or "")
            dens = parse_density_from_text(report)
            if dens in dens_c:
                dens_c[dens] += 1.0
            soft = set(parse_soft_signs(report))
            for s in _SOFT_VOCAB:
                if s in soft:
                    soft_c[s] += 1.0
            ab = set(parse_absences(report))
            for a in _ABSENCE_VOCAB:
                if a in ab:
                    abs_c[a] += 1.0
            cid = str(row.get("id") or row.get("case_id") or "").strip()
            if images_dir and masks_dir and cid:
                img = Path(images_dir) / f"{cid}.png"
                if not img.exists():
                    img = Path(images_dir) / f"{cid}.jpg"
                msk = Path(masks_dir) / f"{cid}.png"
                if img.exists() and msk.exists():
                    _has, frac, _note, st = probe_mask_solid_core(
                        img, msk, min_gap=0.0, min_solid_frac=0.0
                    )
                    fracs.append(float(frac or 0.0))
                    gaps.append(float(st.get("gap") or 0.0))
            n += 1

    if n <= 0:
        return _default_marginals()

    soft_rate = {s: (soft_c[s] + DEFAULT_LAPLACE_ALPHA) / (n + 2 * DEFAULT_LAPLACE_ALPHA)
                 for s in _SOFT_VOCAB}
    abs_rate = {a: (abs_c[a] + DEFAULT_LAPLACE_ALPHA) / (n + 2 * DEFAULT_LAPLACE_ALPHA)
                for a in _ABSENCE_VOCAB}
    return FeatureMarginals(
        density_counts=dens_c,
        soft_sign_rate=soft_rate,
        absence_rate=abs_rate,
        mask_frac_values=(
            np.asarray(fracs, dtype=np.float64)
            if fracs
            else _default_marginals().mask_frac_values
        ),
        mask_gap_values=(
            np.asarray(gaps, dtype=np.float64)
            if gaps
            else _default_marginals().mask_gap_values
        ),
    )


def get_marginals(
    jsonl: str | Path | None = None,
    **kwargs: Any,
) -> FeatureMarginals:
    global _MARGINAL_CACHE
    if jsonl is not None:
        _MARGINAL_CACHE = fit_marginals_from_jsonl(jsonl, **kwargs)
        return _MARGINAL_CACHE
    if _MARGINAL_CACHE is not None:
        return _MARGINAL_CACHE
    # Auto-fit from Shenzhen train if present.
    root = Path(__file__).resolve().parents[1]
    train = root / "shenzhen_processed" / "lung_train_split.jsonl"
    images = root / "shenzhen_processed" / "images"
    masks = root / "shenzhen_processed" / "masks"
    if train.exists():
        try:
            _MARGINAL_CACHE = fit_marginals_from_jsonl(
                train,
                images_dir=images if images.is_dir() else None,
                masks_dir=masks if masks.is_dir() else None,
                limit=400,
            )
            return _MARGINAL_CACHE
        except Exception:
            pass
    _MARGINAL_CACHE = _default_marginals()
    return _MARGINAL_CACHE


# ── intervention constructors (Appendix B) ──────────────────────────────


def sample_binary_flip(value: bool, rng: np.random.Generator) -> bool:
    """Binary features: flip (paper). ``rng`` unused but kept for API symmetry."""
    del rng
    return not value


def sample_categorical(
    current: str,
    counts: dict[str, float],
    rng: np.random.Generator,
    *,
    alpha: float = DEFAULT_LAPLACE_ALPHA,
) -> str:
    """Discrete: Laplace-smoothed marginal, draw ≠ current."""
    keys = list(counts.keys())
    if not keys:
        return current
    weights = np.array([float(counts[k]) + alpha for k in keys], dtype=np.float64)
    # Zero-out current so we always intervene.
    for i, k in enumerate(keys):
        if k == current:
            weights[i] = 0.0
    if weights.sum() <= 0:
        # Only one category — fall back to any other key if possible.
        alts = [k for k in keys if k != current]
        return alts[0] if alts else current
    probs = weights / weights.sum()
    return str(rng.choice(keys, p=probs))


def sample_continuous_gmm(
    x_obs: float,
    support: np.ndarray,
    rng: np.random.Generator,
    *,
    n_components: int = DEFAULT_GMM_COMPONENTS,
    max_tries: int = 20,
) -> float:
    """Continuous: GMM fit; drop component owning x_obs; sample remainder.

    Paper Appendix B.3 / Algorithm 3. Falls back to support quantiles if
    GMM is degenerate.
    """
    vals = np.asarray(support, dtype=np.float64).reshape(-1)
    vals = vals[np.isfinite(vals)]
    if vals.size < 2:
        # Jitter away from observation.
        return float(x_obs + rng.normal(0.0, 0.1 + abs(x_obs) * 0.05))

    try:
        from sklearn.mixture import GaussianMixture

        k = int(min(n_components, max(1, vals.size // 3)))
        k = max(1, k)
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            random_state=int(rng.integers(0, 1_000_000)),
            reg_covar=1e-4,
        )
        gmm.fit(vals.reshape(-1, 1))
        # Component with highest responsibility for x_obs.
        resp = gmm.predict_proba(np.array([[x_obs]], dtype=np.float64))[0]
        drop = int(np.argmax(resp))
        weights = gmm.weights_.copy()
        weights[drop] = 0.0
        if weights.sum() <= 1e-12:
            # All mass on one component — sample from empirical support
            # excluding nearest neighbours of x_obs.
            order = np.argsort(np.abs(vals - x_obs))
            far = vals[order[max(1, len(order) // 3) :]]
            if far.size == 0:
                far = vals
            return float(rng.choice(far))
        weights = weights / weights.sum()
        for _ in range(max_tries):
            comp = int(rng.choice(k, p=weights))
            mean = gmm.means_[comp, 0]
            cov = gmm.covariances_[comp]
            var = float(cov[0, 0]) if cov.ndim == 2 else float(cov)
            a = float(rng.normal(mean, max(np.sqrt(var), 1e-3)))
            # Prefer draws that actually move.
            if abs(a - x_obs) > 1e-3:
                return a
        return float(rng.choice(vals))
    except Exception:
        # Quantile fallback: draw from tails away from x_obs.
        lo, hi = np.quantile(vals, [0.1, 0.9])
        if x_obs <= np.median(vals):
            return float(rng.uniform(hi, float(vals.max()) + 1e-6))
        return float(rng.uniform(float(vals.min()), lo + 1e-6))


# ── apply interventions on scaffolds ────────────────────────────────────


def _with_density(
    scaffold: StructuredNoduleScaffold, density: Density
) -> StructuredNoduleScaffold:
    cf = deepcopy(scaffold)
    cf.density = density
    cf.text_density = density
    if density == "pure_ground_glass":
        cf.solid_component_mm = 0.0
        cf.solid_component_source = "inferred"
        cf.mask_solid_frac = 0.0
    elif density == "solid":
        cf.solid_component_mm = None
        cf.solid_component_source = "inferred"
        if not cf.mask_solid_frac or cf.mask_solid_frac < 0.5:
            cf.mask_solid_frac = 0.8
    else:
        cf.solid_component_mm = None
        cf.solid_component_source = None
        if not cf.mask_solid_frac or cf.mask_solid_frac <= 0:
            cf.mask_solid_frac = 0.2
    return cf


def _with_soft_signs(
    scaffold: StructuredNoduleScaffold, soft_signs: list[str]
) -> StructuredNoduleScaffold:
    cf = deepcopy(scaffold)
    cf.soft_signs = list(soft_signs)
    return cf


def _with_absences(
    scaffold: StructuredNoduleScaffold, absences: list[str]
) -> StructuredNoduleScaffold:
    cf = deepcopy(scaffold)
    cf.absences = list(absences)
    return cf


def _with_mask_frac(
    scaffold: StructuredNoduleScaffold, frac: float
) -> StructuredNoduleScaffold:
    cf = deepcopy(scaffold)
    cf.mask_solid_frac = float(np.clip(frac, 0.0, 1.0))
    return cf


def _with_mask_gap(
    scaffold: StructuredNoduleScaffold, gap: float
) -> StructuredNoduleScaffold:
    cf = deepcopy(scaffold)
    cf.mask_solid_gap = float(max(0.0, gap))
    return cf


# ── core: intervene → observe → aggregate ───────────────────────────────


def _aggregate_taus(
    taus: Sequence[float],
    aggregation: AggName = "max",
) -> tuple[float, float]:
    """Return (signed_tau, abs_tau) per paper aggregation.

    ``max`` selects the sample with largest |τ| and keeps its sign
    (paper: max of τ's in C.1; we use max-|τ| so negative shocks count).
    """
    if not taus:
        return 0.0, 0.0
    arr = np.asarray(list(taus), dtype=np.float64)
    if aggregation == "mean":
        t = float(arr.mean())
        return t, abs(t)
    # max-|τ|
    idx = int(np.argmax(np.abs(arr)))
    t = float(arr[idx])
    return t, abs(t)


def estimate_feature_effect(
    scaffold: StructuredNoduleScaffold,
    *,
    field: str,
    feature_type: str,
    sample_fn,
    apply_fn,
    y_c: float,
    label_c: str | None,
    n_samples: int = DEFAULT_B,
    aggregation: AggName = "max",
    rng: np.random.Generator | None = None,
    note: str = "",
) -> CausalEffect:
    """Paper loop for one feature: B interventions → aggregate τ."""
    rng = rng or np.random.default_rng(0)
    sample_taus: list[float] = []
    best_cf_label = label_c
    best_y_t = y_c
    best_intervention = ""

    for _ in range(max(1, n_samples)):
        a = sample_fn(rng)
        cf = apply_fn(scaffold, a)
        y_t, lab_t = outcome_score(cf)
        tau = float(y_t - y_c)
        sample_taus.append(tau)
        # Track CF of the sample that currently maximises |τ|.
        if not sample_taus or abs(tau) >= max(abs(t) for t in sample_taus[:-1] or [0.0]):
            best_cf_label = lab_t
            best_y_t = y_t
            best_intervention = str(a)

    tau_hat, abs_tau = _aggregate_taus(sample_taus, aggregation=aggregation)
    if sample_taus and aggregation == "mean":
        best_y_t = y_c + tau_hat
        best_cf_label = label_c

    return CausalEffect(
        field=field,
        intervention=best_intervention,
        baseline_label=label_c,
        counterfactual_label=best_cf_label,
        tau=tau_hat,
        abs_tau=abs_tau,
        note=note or f"CIExplainer B={n_samples} agg={aggregation}",
        y_c=y_c,
        y_t=float(best_y_t),
        n_samples=len(sample_taus),
        sample_taus=sample_taus,
        aggregation=aggregation,
        feature_type=feature_type,
    )


def _node_effect(
    field: str,
    child_effects: Sequence[CausalEffect],
    *,
    y_c: float,
    label_c: str | None,
) -> CausalEffect:
    """CE_node = max_i |CE_i| (paper node aggregation)."""
    if not child_effects:
        return CausalEffect(
            field=field,
            intervention="none",
            baseline_label=label_c,
            counterfactual_label=label_c,
            tau=0.0,
            abs_tau=0.0,
            y_c=y_c,
            y_t=y_c,
            feature_type="node",
            note="no child features",
        )
    best = max(child_effects, key=lambda e: e.abs_tau)
    return CausalEffect(
        field=field,
        intervention=best.intervention,
        baseline_label=label_c,
        counterfactual_label=best.counterfactual_label,
        tau=best.tau,
        abs_tau=best.abs_tau,
        note=f"node CE = max_i |CE_i| over {len(child_effects)} features "
             f"(winner={best.field})",
        y_c=y_c,
        y_t=best.y_t,
        n_samples=best.n_samples,
        sample_taus=list(best.sample_taus),
        aggregation=best.aggregation,
        feature_type="node",
    )


def compute_causal_effects(
    scaffold: StructuredNoduleScaffold,
    *,
    n_samples: int = DEFAULT_B,
    aggregation: AggName = "max",
    top_l: int = DEFAULT_TOP_L,
    marginals: FeatureMarginals | None = None,
    seed: int = 0,
) -> tuple[list[CausalEffect], float, str | None]:
    """Full CIExplainer feature/node CE pass.

    Returns ``(effects_sorted_by_|τ|, y_c, baseline_label)``.
    """
    marg = marginals or get_marginals()
    rng = np.random.default_rng(seed)
    y_c, label_c = outcome_score(scaffold)

    effects: list[CausalEffect] = []

    # ── density (categorical) ──────────────────────────────────────────
    cur_d = scaffold.density if scaffold.density in _DENSITY_LEVELS else "part_solid"

    def _sample_density(r: np.random.Generator) -> str:
        return sample_categorical(cur_d, marg.density_counts, r)

    effects.append(
        estimate_feature_effect(
            scaffold,
            field="density",
            feature_type="categorical",
            sample_fn=_sample_density,
            apply_fn=lambda sc, a: _with_density(sc, a),  # type: ignore[arg-type]
            y_c=y_c,
            label_c=label_c,
            n_samples=n_samples,
            aggregation=aggregation,
            rng=rng,
            note="categorical Laplace-marginal intervention on density",
        )
    )

    # ── soft signs: each binary presence + node aggregate ──────────────
    soft_children: list[CausalEffect] = []
    present = set(scaffold.soft_signs)
    for sign in _SOFT_VOCAB:
        # Only probe signs that are present OR have non-trivial train rate
        # (paper intervenes on node features; we flip presence bit).
        is_on = sign in present
        if not is_on and marg.soft_sign_rate.get(sign, 0) < 0.05:
            continue

        def _make_soft_sampler(s: str, on: bool):
            def _sample(r: np.random.Generator) -> str:
                flipped = sample_binary_flip(on, r)
                return f"{'add' if flipped else 'remove'}:{s}"

            return _sample

        def _make_soft_apply(s: str, on: bool):
            def _apply(sc: StructuredNoduleScaffold, _a: str) -> StructuredNoduleScaffold:
                signs = set(sc.soft_signs)
                if on:
                    signs.discard(s)
                else:
                    signs.add(s)
                return _with_soft_signs(sc, sorted(signs))

            return _apply

        soft_children.append(
            estimate_feature_effect(
                scaffold,
                field=f"soft_signs:{sign}",
                feature_type="binary",
                sample_fn=_make_soft_sampler(sign, is_on),
                apply_fn=_make_soft_apply(sign, is_on),
                y_c=y_c,
                label_c=label_c,
                n_samples=1,  # binary flip is deterministic
                aggregation=aggregation,
                rng=rng,
                note=f"binary flip of soft sign '{sign}'",
            )
        )
    if soft_children:
        effects.append(
            _node_effect(
                "soft_signs", soft_children, y_c=y_c, label_c=label_c
            )
        )
        effects.extend(soft_children)

    # Explicit clear-all probe (over-call detector).
    if scaffold.soft_signs:
        y_t, lab_t = outcome_score(_with_soft_signs(scaffold, []))
        tau = float(y_t - y_c)
        effects.append(
            CausalEffect(
                field="soft_signs",
                intervention=_SOFT_CLEAR,
                baseline_label=label_c,
                counterfactual_label=lab_t,
                tau=tau,
                abs_tau=abs(tau),
                note="clear-all soft signs (over-call probe)",
                y_c=y_c,
                y_t=y_t,
                n_samples=1,
                sample_taus=[tau],
                aggregation=aggregation,
                feature_type="binary",
            )
        )

    # ── absences: binary + node ────────────────────────────────────────
    abs_children: list[CausalEffect] = []
    present_abs = set(scaffold.absences)
    for ab in _ABSENCE_VOCAB:
        is_on = ab in present_abs
        if not is_on and marg.absence_rate.get(ab, 0) < 0.05:
            continue

        def _make_abs_apply(a_name: str, on: bool):
            def _apply(sc: StructuredNoduleScaffold, _a: str) -> StructuredNoduleScaffold:
                vals = set(sc.absences)
                if on:
                    vals.discard(a_name)
                else:
                    vals.add(a_name)
                return _with_absences(sc, sorted(vals))

            return _apply

        abs_children.append(
            estimate_feature_effect(
                scaffold,
                field=f"absences:{ab}",
                feature_type="binary",
                sample_fn=lambda r, name=ab, on=is_on: (
                    f"{'remove' if on else 'add'}:{name}"
                ),
                apply_fn=_make_abs_apply(ab, is_on),
                y_c=y_c,
                label_c=label_c,
                n_samples=1,
                aggregation=aggregation,
                rng=rng,
                note=f"binary flip of absence '{ab}'",
            )
        )
    if abs_children:
        effects.append(
            _node_effect("absences", abs_children, y_c=y_c, label_c=label_c)
        )
        effects.extend(abs_children)

    if scaffold.absences:
        y_t, lab_t = outcome_score(_with_absences(scaffold, []))
        tau = float(y_t - y_c)
        effects.append(
            CausalEffect(
                field="absences",
                intervention=_ABSENCE_CLEAR,
                baseline_label=label_c,
                counterfactual_label=lab_t,
                tau=tau,
                abs_tau=abs(tau),
                note="clear-all absences probe",
                y_c=y_c,
                y_t=y_t,
                n_samples=1,
                sample_taus=[tau],
                aggregation=aggregation,
                feature_type="binary",
            )
        )

    # ── continuous mask solid frac / gap ───────────────────────────────
    frac0 = float(scaffold.mask_solid_frac or 0.0)
    gap0 = float(scaffold.mask_solid_gap or 0.0)
    support_frac = marg.mask_frac_values
    support_gap = marg.mask_gap_values

    if support_frac is not None and support_frac.size > 0:
        effects.append(
            estimate_feature_effect(
                scaffold,
                field="mask_solid_frac",
                feature_type="continuous",
                sample_fn=lambda r: sample_continuous_gmm(
                    frac0, support_frac, r
                ),
                apply_fn=lambda sc, a: _with_mask_frac(sc, float(a)),
                y_c=y_c,
                label_c=label_c,
                n_samples=n_samples,
                aggregation=aggregation,
                rng=rng,
                note="GMM continuous intervention on mask_solid_frac",
            )
        )

    if support_gap is not None and support_gap.size > 0:
        effects.append(
            estimate_feature_effect(
                scaffold,
                field="mask_solid_gap",
                feature_type="continuous",
                sample_fn=lambda r: sample_continuous_gmm(
                    gap0, support_gap, r
                ),
                apply_fn=lambda sc, a: _with_mask_gap(sc, float(a)),
                y_c=y_c,
                label_c=label_c,
                n_samples=n_samples,
                aggregation=aggregation,
                rng=rng,
                note="GMM continuous intervention on mask_solid_gap",
            )
        )

    effects_sorted = sorted(effects, key=lambda e: -e.abs_tau)
    del top_l  # ranking done by caller
    return effects_sorted, y_c, label_c


# ── drivers / public attribute API ──────────────────────────────────────


def _drivers_from_effects(
    scaffold: StructuredNoduleScaffold,
    effects: Sequence[CausalEffect],
    predicted_label: str | None,
    top_l: int,
) -> list[DecisionDriver]:
    suggested, rule = scaffold.suggested_rule()
    # Prefer node-level / primary fields over soft_signs:spiculation children.
    primary = [
        e
        for e in effects
        if ":" not in e.field or e.feature_type == "node"
    ]
    ranked = sorted(primary, key=lambda e: -e.abs_tau)
    drivers: list[DecisionDriver] = []
    seen: set[str] = set()

    for e in ranked:
        if len(drivers) >= top_l:
            break
        if e.abs_tau <= 1e-9 and e.field not in ("density", "absences"):
            continue
        fname = e.field.split(":")[0]
        if fname in seen:
            continue
        if fname == "density":
            drivers.append(
                DecisionDriver(
                    field="density",
                    value=scaffold.density,
                    rule=rule if suggested else "ciexplainer",
                    note=(
                        f"|τ|={e.abs_tau:.3f} via do({e.intervention}); "
                        f"Y {e.y_c:.3f}→{e.y_t:.3f}"
                        if e.y_c is not None and e.y_t is not None
                        else f"|τ|={e.abs_tau:.3f} via do({e.intervention})"
                    ),
                )
            )
        elif fname == "soft_signs":
            drivers.append(
                DecisionDriver(
                    field="soft_signs",
                    value=list(scaffold.soft_signs),
                    rule="ciexplainer_node",
                    note=(
                        f"CE_node |τ|={e.abs_tau:.3f} "
                        f"(intervention={e.intervention})"
                    ),
                )
            )
        elif fname == "absences":
            drivers.append(
                DecisionDriver(
                    field="absences",
                    value=list(scaffold.absences),
                    rule="ciexplainer_node",
                    note=f"CE_node |τ|={e.abs_tau:.3f}",
                )
            )
        else:
            drivers.append(
                DecisionDriver(
                    field=fname,
                    value=e.intervention,
                    rule="ciexplainer",
                    note=f"τ={e.tau:+.3f} (B={e.n_samples}, {e.feature_type})",
                )
            )
        seen.add(fname)

    if (
        predicted_label
        and suggested
        and predicted_label != suggested
        and "label_vs_scaffold_rule" not in seen
    ):
        drivers.append(
            DecisionDriver(
                field="label_vs_scaffold_rule",
                value={"scaffold_suggests": suggested, "chosen": predicted_label},
                rule="override",
                note="predicted label differs from Stage-I / causal baseline",
            )
        )
    return drivers[:top_l]


def attribute_scaffold(
    scaffold: StructuredNoduleScaffold,
    *,
    predicted_label: str | None = None,
    top_l: int = DEFAULT_TOP_L,
    n_samples: int = DEFAULT_B,
    aggregation: AggName = "max",
    seed: int = 0,
    marginals: FeatureMarginals | None = None,
) -> CausalAttribution:
    """Run CIExplainer intervene–observe–aggregate on one scaffold."""
    effects, y_c, baseline_label = compute_causal_effects(
        scaffold,
        n_samples=n_samples,
        aggregation=aggregation,
        top_l=top_l,
        marginals=marginals,
        seed=seed,
    )

    soft_overcall = False
    if scaffold.density == "pure_ground_glass" and scaffold.soft_signs:
        soft_overcall = True
        clear = next(
            (e for e in effects if e.intervention == _SOFT_CLEAR),
            None,
        )
        if clear is not None and clear.abs_tau < 0.05:
            soft_overcall = True

    notes: list[str] = [
        f"CIExplainer: Y=E[sev|x], B={n_samples}, agg={aggregation}, "
        f"node CE = max_i |CE_i|"
    ]
    if baseline_label is None:
        notes.append("baseline label inconclusive under Stage-I / rules")
    if soft_overcall:
        notes.append(
            "soft_sign_overcall_risk: do not let soft signs upgrade "
            "pure_ground_glass → IAC"
        )

    # Keep only node/primary effects in the exported ranking (cleaner traces).
    export_effects = [
        e
        for e in effects
        if e.feature_type == "node"
        or ":" not in e.field
        or e.intervention in (_SOFT_CLEAR, _ABSENCE_CLEAR)
    ]
    # One row per field name (keep max |τ|).
    by_field: dict[str, CausalEffect] = {}
    for e in export_effects:
        prev = by_field.get(e.field)
        if prev is None or e.abs_tau > prev.abs_tau:
            by_field[e.field] = e
    export_effects = sorted(by_field.values(), key=lambda e: -e.abs_tau)

    top_drivers = _drivers_from_effects(
        scaffold, effects, predicted_label, top_l=top_l
    )

    if scaffold.absences and not any(d.field == "absences" for d in top_drivers):
        top_drivers.append(
            DecisionDriver(
                field="absences",
                value=list(scaffold.absences),
                rule="absence_as_evidence",
                note="listed absences (positive evidence)",
            )
        )
        top_drivers = top_drivers[:top_l]

    if (
        soft_overcall
        and scaffold.soft_signs
        and not any(d.field == "soft_signs" for d in top_drivers)
    ):
        top_drivers.append(
            DecisionDriver(
                field="soft_signs",
                value=list(scaffold.soft_signs),
                rule="supporting_only",
                note="low-|τ| under pure_ground_glass clear-all probe",
            )
        )
        top_drivers = top_drivers[:top_l]

    return CausalAttribution(
        case_id=scaffold.case_id,
        baseline_label=baseline_label,
        predicted_label=predicted_label,
        effects=export_effects,
        top_drivers=top_drivers,
        soft_sign_overcall_risk=soft_overcall,
        notes=notes,
        method=f"ciexplainer_B{n_samples}_{aggregation}",
        y_c=y_c,
    )


def attribution_from_filters(
    filters: dict[str, Any] | None,
) -> CausalAttribution | None:
    """Build attribution from tool ``filters`` when no case context is bound."""
    if not filters:
        return None
    facts = filters.get("facts") if isinstance(filters.get("facts"), dict) else {}
    density = filters.get("density") or facts.get("density")
    if not density:
        return None
    soft = filters.get("soft_signs") or facts.get("soft_signs") or []
    absences = filters.get("absences") or facts.get("absences") or []
    if isinstance(soft, str):
        soft = [s.strip() for s in soft.split(",") if s.strip()]
    if isinstance(absences, str):
        absences = [a.strip() for a in absences.split(",") if a.strip()]
    scaffold = StructuredNoduleScaffold(
        case_id=str(filters.get("case_id") or "from_filters"),
        density=density,  # type: ignore[arg-type]
        soft_signs=list(soft),
        absences=list(absences),
    )
    from lung_agents.scaffold import normalize_density

    scaffold.density = normalize_density(str(density))
    return attribute_scaffold(scaffold)


# ── GraphRAG gate / fidelity (unchanged behaviour) ──────────────────────


def gate_evidence_chunks(
    chunks: Iterable[dict[str, Any]] | Iterable[Any],
    attribution: CausalAttribution,
    *,
    text_attr: str = "text",
) -> list[Any]:
    """Drop evidence snippets that conflict with causal drivers."""
    kept: list[Any] = []
    for chunk in chunks:
        text = (
            chunk.get(text_attr, "")
            if isinstance(chunk, dict)
            else getattr(chunk, text_attr, "") or getattr(chunk, "content", "")
        )
        text_l = str(text).lower()
        if attribution.soft_sign_overcall_risk:
            invasive = any(
                k in text_l
                for k in (
                    "invasive adenocarcinoma",
                    "→ iac",
                    "-> iac",
                    "suggest iac",
                    "mandates iac",
                    "spiculation and pleural",
                )
            )
            protective = any(
                k in text_l
                for k in (
                    "pure ground-glass",
                    "pure ggn",
                    "→ ais",
                    "-> ais",
                    "overcall",
                    "does not mandate",
                    "still ais",
                )
            )
            if invasive and not protective:
                continue
        kept.append(chunk)
    return kept


def fidelity_vs_gt_rule(
    attribution: CausalAttribution,
    gt_label: str | None,
) -> dict[str, Any]:
    """Explanation-fidelity proxy when GT class is known."""
    if not gt_label or gt_label not in ALL_LABELS:
        return {"evaluated": False}
    dens_driver = next(
        (d for d in attribution.top_drivers if d.field == "density"), None
    )
    compatible = attribution.baseline_label == gt_label
    return {
        "evaluated": True,
        "gt_label": gt_label,
        "rule_baseline": attribution.baseline_label,
        "baseline_matches_gt": compatible,
        "y_c": attribution.y_c,
        "method": attribution.method,
        "density_driver": dens_driver.to_dict() if dens_driver else None,
        "soft_sign_overcall_risk": attribution.soft_sign_overcall_risk,
    }


# Back-compat aliases used by older call sites / tests.
def _predict(scaffold: StructuredNoduleScaffold) -> str | None:
    return _predict_label(scaffold)


def enumerate_interventions(
    scaffold: StructuredNoduleScaffold,
) -> list[tuple[str, str, StructuredNoduleScaffold, str]]:
    """Legacy single-shot clinical probes (kept for evaluate_causal tooling)."""
    out: list[tuple[str, str, StructuredNoduleScaffold, str]] = []
    for dens in _DENSITY_LEVELS:
        if dens == scaffold.density:
            continue
        out.append(
            (
                "density",
                dens,
                _with_density(scaffold, dens),
                "legacy density probe",
            )
        )
    if scaffold.soft_signs:
        out.append(
            (
                "soft_signs",
                _SOFT_CLEAR,
                _with_soft_signs(scaffold, []),
                "legacy clear soft",
            )
        )
    return out
