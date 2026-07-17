"""End-to-end top-k sampling + reranking evaluation.

Ties together the :class:`~gcms_transformer.inference.sampling.TopKSampler` and
:class:`~gcms_transformer.inference.reranking.CandidateReranker` to score a
model on an input CSV, reporting cumulative top-k accuracy and the cumulative
mean best Tanimoto in top-k for three orderings: the model's original order, a
pure frequency-consensus order, and the selected reference-based rerank mode.

Outputs (written to the output directory):

* ``predictions_long.csv`` - one row per (spectrum, unique candidate).
* ``topk_accuracy.csv`` - per-k accuracy, cumulative Tanimoto, and per-rank
  Tanimoto/validity for each ordering.
* ``overall_summary.csv`` - a single-row headline summary.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..config import DEFAULT_MAX_MZ, ParameterDict
from ..data.structures import EISpectrum
from ..data.tokenizer import SmilesTokenizer
from ..inference.reranking import Candidate, CandidateReranker, annotate, tanimoto
from ..inference.sampling import TopKSampler
from ..utils.checkpoints import build_model_from_checkpoint, resolve_checkpoint_path
from ..utils.performance import configure_for_speed

# Internal tags for the three orderings compared throughout.
_ORIG, _FREQ, _FULL = "orig", "freq", "full"
_TAGS = (_ORIG, _FREQ, _FULL)


@dataclass
class TopKRerankConfig:
    """Configuration for a top-k rerank evaluation run.

    Attributes:
        config_path: Path to the model/hyper-parameter JSON config.
        input_csv: Input CSV with ``SMILES`` and ``SPECTRUM`` columns.
        output_dir: Directory to write result CSVs into.
        model_path: Explicit checkpoint path; auto-resolved when ``None``.
        batch_size: Outer batch (spectra per encoder pass); auto-sized if ``None``.
        num_samples: Stochastic samples drawn per spectrum.
        sampling_top_k: Vocabulary top-k filter inside the sampler.
        temperature: Sampling temperature.
        top_k: Number of final ranked candidates to evaluate.
        rerank_mode: One of the reference-based rerank modes.
        max_rows: Optional cap on the number of input rows.
        seed: Optional RNG seed for reproducible sampling.
        target_bn: Target effective decoder batch (B x N) used when auto-sizing.
        show_progress: Whether to display progress bars.
    """

    config_path: str
    input_csv: str
    output_dir: str = "topk_rerank_out"
    model_path: Optional[str] = None
    batch_size: Optional[int] = None
    num_samples: int = 100
    sampling_top_k: int = 5
    temperature: float = 1.0
    top_k: int = 10
    rerank_mode: str = "hierarchical"
    max_rows: Optional[int] = None
    seed: Optional[int] = None
    target_bn: int = 512
    show_progress: bool = True


def load_inference_csv(
    csv_path: str, max_mz: int = DEFAULT_MAX_MZ
) -> Tuple[List[Optional[EISpectrum]], List[str], "Any"]:
    """Load spectra and ground-truth SMILES from an inference CSV.

    Args:
        csv_path: Path to a CSV with ``SMILES`` and ``SPECTRUM`` columns.
        max_mz: Maximum ``m/z`` used to build dense intensity vectors.

    Returns:
        ``(spectra, truths, dataframe)`` where ``spectra`` may contain ``None``
        for rows whose spectrum failed to parse.

    Raises:
        ValueError: If the required columns are missing.
    """
    import ast

    import pandas as pd

    def _parse_spectrum(spectrum_str: str) -> List[float]:
        spectrum_dict = ast.literal_eval(spectrum_str)
        vector = np.zeros(max_mz)
        for mz, intensity in spectrum_dict.items():
            mz_int = int(mz)
            if 0 < mz_int <= max_mz:
                vector[mz_int - 1] = float(intensity)
        peak = np.max(vector)
        if peak > 0:
            vector = vector / peak
        vector = np.around(vector, 5)
        vector[vector < 0.005] = 0
        return vector.tolist()

    df = pd.read_csv(csv_path)
    if "SMILES" not in df.columns or "SPECTRUM" not in df.columns:
        raise ValueError("Input CSV must contain both 'SMILES' and 'SPECTRUM' columns.")

    spectra: List[Optional[EISpectrum]] = []
    truths: List[str] = []
    for idx, row in df.iterrows():
        try:
            spectra.append(EISpectrum(_parse_spectrum(str(row["SPECTRUM"]))))
        except Exception as exc:  # noqa: BLE001 - skip unparseable rows.
            print(f"[Warning] Failed to parse spectrum at row {idx}: {exc}")
            spectra.append(None)
        truths.append(str(row["SMILES"]))

    valid = sum(s is not None for s in spectra)
    print(f"[Input] Loaded {len(spectra)} rows from {csv_path} ({valid} valid spectra)")
    return spectra, truths, df


def hits_and_cum_best_tani(
    ordered: List[Candidate], true_canon: str, true_mol: Any, max_k: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Cumulative exact-match hits and running-best Tanimoto within top-k.

    Args:
        ordered: Candidates in ranked order for one spectrum.
        true_canon: Canonical SMILES of the ground-truth molecule.
        true_mol: RDKit molecule of the ground truth.
        max_k: Number of ranks to accumulate over.

    Returns:
        ``(hits, cum_best_tani)`` each of shape ``(max_k,)``. ``hits[k-1]`` is
        ``1`` once the true molecule appears within top-k; ``cum_best_tani``
        is the monotonically non-decreasing best Tanimoto within top-k.
    """
    hits = np.zeros(max_k, dtype=np.int64)
    cum_best_tani = np.zeros(max_k, dtype=np.float64)
    found: Optional[int] = None
    running_best = 0.0
    for idx in range(max_k):
        if idx < len(ordered):
            cand = ordered[idx]
            if cand.is_valid:
                if found is None and cand.canonical == true_canon:
                    found = idx + 1
                sim = tanimoto(true_mol, cand.pred_mol)
                if sim > running_best:
                    running_best = sim
        cum_best_tani[idx] = running_best
    if found is not None:
        hits[found - 1 :] = 1
    return hits, cum_best_tani


class TopKRerankEvaluator:
    """Orchestrate a full top-k sampling + reranking evaluation."""

    def __init__(self, parameter_dict: ParameterDict, config: TopKRerankConfig) -> None:
        self.parameter_dict = parameter_dict
        self.config = config
        self.max_k = config.top_k
        self.reranker = CandidateReranker(config.rerank_mode)
        self.freq_reranker = CandidateReranker("frequency_only")

    # -- setup ---------------------------------------------------------------

    def _resolve_outer_batch(self) -> int:
        """Choose the outer batch size, auto-sizing to hit ``target_bn``."""
        cfg = self.config
        if cfg.batch_size is not None:
            return cfg.batch_size
        base_bs = self.parameter_dict.get("batch_size", 64)
        suggested = max(1, cfg.target_bn // cfg.num_samples)
        return min(base_bs, suggested)

    # -- evaluation ----------------------------------------------------------

    def _score_spectrum(
        self, true_smi: str, samples: List[str]
    ) -> Optional[Dict[str, Any]]:
        """Score one spectrum across the three orderings.

        Returns ``None`` when the ground-truth SMILES is itself invalid.
        """
        true_canon, true_formula, true_mw, true_mol = annotate(true_smi)
        if true_canon is None:
            return None

        groups = CandidateReranker.build_candidate_groups(samples)
        orders = {
            _ORIG: CandidateReranker.order_by_first_appearance(samples, groups),
            _FREQ: self.freq_reranker.rerank(groups, true_formula, true_mw),
            _FULL: self.reranker.rerank(groups, true_formula, true_mw),
        }

        hits: Dict[str, np.ndarray] = {}
        cum_tani: Dict[str, np.ndarray] = {}
        for tag, ordered in orders.items():
            hits[tag], cum_tani[tag] = hits_and_cum_best_tani(
                ordered, true_canon, true_mol, self.max_k
            )

        return {
            "true_canon": true_canon,
            "true_formula": true_formula,
            "true_mw": true_mw,
            "true_mol": true_mol,
            "groups": groups,
            "orders": orders,
            "hits": hits,
            "cum_tani": cum_tani,
        }

    def run(self) -> "Any":
        """Execute sampling, reranking, scoring, and output writing.

        Returns:
            The per-k summary as a pandas DataFrame.
        """
        import pandas as pd
        import torch

        cfg = self.config
        if cfg.seed is not None:
            torch.manual_seed(cfg.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(cfg.seed)

        configure_for_speed()
        device = torch.device(
            self.parameter_dict.get("gpu", "cuda:0")
            if torch.cuda.is_available()
            else "cpu"
        )
        print(f"[Setup] Device: {device}")

        outer_bs = self._resolve_outer_batch()
        print(
            f"[Setup] Sampling: num_samples={cfg.num_samples}, "
            f"sampling_top_k={cfg.sampling_top_k}, temperature={cfg.temperature}"
        )
        print(f"[Setup] Eval top-k={self.max_k}, rerank_mode={cfg.rerank_mode}")
        print(
            f"[Setup] Outer batch={outer_bs}, "
            f"effective decoder batch B*N={outer_bs * cfg.num_samples}"
        )

        model_path = resolve_checkpoint_path(self.parameter_dict, cfg.model_path)
        model = build_model_from_checkpoint(self.parameter_dict, model_path, device)
        print(f"[Model] Loaded checkpoint: {model_path}")
        tokenizer = SmilesTokenizer(self.parameter_dict)

        spectra, true_smiles, _ = load_inference_csv(cfg.input_csv)
        if cfg.max_rows is not None:
            spectra = spectra[: cfg.max_rows]
            true_smiles = true_smiles[: cfg.max_rows]
            print(f"[Setup] Capped to first {cfg.max_rows} rows.")

        print(
            f"\n[Sampling] Drawing {cfg.num_samples} samples for {len(spectra)} spectra..."
        )
        sampler = TopKSampler(model, self.parameter_dict, tokenizer)
        t0 = time.time()
        raw_samples = sampler.sample_dataset(
            spectra,
            batch_size=outer_bs,
            num_samples=cfg.num_samples,
            sampling_top_k=cfg.sampling_top_k,
            temperature=cfg.temperature,
            show_progress=cfg.show_progress,
        )
        sampling_time = time.time() - t0
        rate = len(spectra) * cfg.num_samples / max(sampling_time, 1e-6)
        print(f"[Sampling] Done in {sampling_time / 60:.2f} min ({rate:.1f} samples/s).")

        summary_rows, long_rows, evaluated, cum_tani_sum = self._accumulate(
            true_smiles, raw_samples
        )
        summary_df = pd.DataFrame(summary_rows)
        self._write_outputs(cfg, long_rows, summary_df, summary_rows, evaluated,
                            cum_tani_sum, sampling_time)
        self._print_summary(summary_rows, evaluated, cum_tani_sum)
        return summary_df

    def _accumulate(
        self, true_smiles: List[str], raw_samples: List[List[str]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int, Dict[str, np.ndarray]]:
        """Aggregate per-spectrum scores into summary and long-form rows."""
        max_k = self.max_k
        mode = self.config.rerank_mode
        pbar = _iter_progress(
            list(zip(true_smiles, raw_samples)),
            self.config.show_progress,
            desc="Reranking",
            unit="spec",
        )

        hits_sum = {t: np.zeros(max_k, dtype=np.int64) for t in _TAGS}
        cum_tani_sum = {t: np.zeros(max_k) for t in _TAGS}
        rank_tani_sum = {t: np.zeros(max_k) for t in _TAGS}
        rank_valid_cnt = {t: np.zeros(max_k, dtype=np.int64) for t in _TAGS}
        rank_total_cnt = {t: np.zeros(max_k, dtype=np.int64) for t in _TAGS}

        evaluated = 0
        long_rows: List[Dict[str, Any]] = []

        for i, (true_smi, samples) in enumerate(pbar):
            scored = self._score_spectrum(true_smi, samples)
            if scored is None:
                continue
            evaluated += 1

            for tag in _TAGS:
                hits_sum[tag] += scored["hits"][tag]
                cum_tani_sum[tag] += scored["cum_tani"][tag]

            for tag, ordered in scored["orders"].items():
                for rank, cand in enumerate(ordered[:max_k], start=1):
                    idx = rank - 1
                    rank_total_cnt[tag][idx] += 1
                    if cand.is_valid:
                        rank_valid_cnt[tag][idx] += 1
                        rank_tani_sum[tag][idx] += tanimoto(
                            scored["true_mol"], cand.pred_mol
                        )

            long_rows.extend(self._long_rows_for(i, true_smi, scored, mode))

        summary_rows = self._build_summary_rows(
            hits_sum, cum_tani_sum, rank_tani_sum, rank_valid_cnt, rank_total_cnt,
            evaluated, mode,
        )
        return summary_rows, long_rows, evaluated, cum_tani_sum

    def _long_rows_for(
        self, row_index: int, true_smi: str, scored: Dict[str, Any], mode: str
    ) -> List[Dict[str, Any]]:
        """Build per-candidate long-form rows for one spectrum."""
        rank_maps = {
            tag: {id(c): r for r, c in enumerate(scored["orders"][tag], 1)}
            for tag in _TAGS
        }
        rows = []
        for cand in scored["groups"]:
            formula_match = (
                cand.pred_formula == scored["true_formula"]
                and cand.pred_formula != "Invalid"
            )
            mw_diff = (
                abs(cand.pred_mw - scored["true_mw"])
                if (cand.pred_mw is not None and scored["true_mw"] is not None)
                else None
            )
            sim = tanimoto(scored["true_mol"], cand.pred_mol)
            exact = cand.is_valid and cand.canonical == scored["true_canon"]
            rows.append(
                {
                    "row_index": row_index,
                    "true_smiles": true_smi,
                    "true_canonical": scored["true_canon"],
                    "true_formula": scored["true_formula"],
                    "true_mw": scored["true_mw"],
                    "rank_original": rank_maps[_ORIG].get(id(cand)),
                    "rank_frequency": rank_maps[_FREQ].get(id(cand)),
                    f"rank_{mode}": rank_maps[_FULL].get(id(cand)),
                    "pred_smiles": cand.pred_smiles,
                    "pred_raw_example": cand.raw_example,
                    "pred_canonical": cand.canonical,
                    "pred_formula": cand.pred_formula,
                    "pred_mw": cand.pred_mw,
                    "sample_count": cand.count,
                    "sample_frequency": round(cand.frequency, 4),
                    "formula_match": bool(formula_match),
                    "mw_abs_diff": (round(mw_diff, 4) if mw_diff is not None else None),
                    "tanimoto_vs_true": round(sim, 4),
                    "exact_match": bool(exact),
                }
            )
        return rows

    def _build_summary_rows(
        self, hits_sum, cum_tani_sum, rank_tani_sum, rank_valid_cnt,
        rank_total_cnt, evaluated, mode,
    ) -> List[Dict[str, Any]]:
        """Assemble the per-k summary rows."""
        denom = max(evaluated, 1)
        rows = []
        for k in range(1, self.max_k + 1):
            idx = k - 1

            def _rank_tani(tag: str) -> float:
                n = rank_total_cnt[tag][idx]
                return (rank_tani_sum[tag][idx] / n) if n > 0 else float("nan")

            def _rank_valid(tag: str) -> float:
                n = rank_total_cnt[tag][idx]
                return (100.0 * rank_valid_cnt[tag][idx] / n) if n > 0 else float("nan")

            acc = {t: 100.0 * hits_sum[t][idx] / denom for t in _TAGS}
            ctani = {t: cum_tani_sum[t][idx] / denom for t in _TAGS}
            tani = {t: _rank_tani(t) for t in _TAGS}
            val = {t: _rank_valid(t) for t in _TAGS}

            rows.append(
                {
                    "k": k,
                    "topk_acc_original_%": round(acc[_ORIG], 4),
                    "topk_acc_frequency_%": round(acc[_FREQ], 4),
                    f"topk_acc_{mode}_%": round(acc[_FULL], 4),
                    "delta_freq_vs_orig_%": round(acc[_FREQ] - acc[_ORIG], 4),
                    f"delta_{mode}_vs_freq_%": round(acc[_FULL] - acc[_FREQ], 4),
                    "cum_best_tani_original": round(ctani[_ORIG], 4),
                    "cum_best_tani_frequency": round(ctani[_FREQ], 4),
                    f"cum_best_tani_{mode}": round(ctani[_FULL], 4),
                    "tani_at_rank_original": _round_or_none(tani[_ORIG]),
                    "tani_at_rank_frequency": _round_or_none(tani[_FREQ]),
                    f"tani_at_rank_{mode}": _round_or_none(tani[_FULL]),
                    "validity_at_rank_original_%": _round_or_none(val[_ORIG]),
                    "validity_at_rank_frequency_%": _round_or_none(val[_FREQ]),
                    f"validity_at_rank_{mode}_%": _round_or_none(val[_FULL]),
                    "n_spectra_with_candidate_at_rank_original": int(
                        rank_total_cnt[_ORIG][idx]
                    ),
                    "n_spectra_with_candidate_at_rank_frequency": int(
                        rank_total_cnt[_FREQ][idx]
                    ),
                    f"n_spectra_with_candidate_at_rank_{mode}": int(
                        rank_total_cnt[_FULL][idx]
                    ),
                }
            )
        return rows

    def _write_outputs(
        self, cfg, long_rows, summary_df, summary_rows, evaluated, cum_tani_sum,
        sampling_time,
    ) -> None:
        """Write the three result CSVs to the output directory."""
        import pandas as pd

        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(long_rows).to_csv(out_dir / "predictions_long.csv", index=False)
        summary_df.to_csv(out_dir / "topk_accuracy.csv", index=False)

        denom = max(evaluated, 1)
        mode = cfg.rerank_mode
        overall = pd.DataFrame(
            [
                {
                    "evaluated_spectra": evaluated,
                    "num_samples": cfg.num_samples,
                    "sampling_top_k": cfg.sampling_top_k,
                    "temperature": cfg.temperature,
                    "rerank_mode": mode,
                    "eval_top_k": self.max_k,
                    "sampling_seconds": round(sampling_time, 2),
                    "top1_acc_original_%": summary_rows[0]["topk_acc_original_%"],
                    "top1_acc_frequency_%": summary_rows[0]["topk_acc_frequency_%"],
                    f"top1_acc_{mode}_%": summary_rows[0][f"topk_acc_{mode}_%"],
                    f"top{self.max_k}_acc_original_%": summary_rows[-1][
                        "topk_acc_original_%"
                    ],
                    f"top{self.max_k}_acc_frequency_%": summary_rows[-1][
                        "topk_acc_frequency_%"
                    ],
                    f"top{self.max_k}_acc_{mode}_%": summary_rows[-1][
                        f"topk_acc_{mode}_%"
                    ],
                    "mean_best_tanimoto_original": round(
                        float(cum_tani_sum[_ORIG][self.max_k - 1] / denom), 4
                    ),
                    "mean_best_tanimoto_frequency": round(
                        float(cum_tani_sum[_FREQ][self.max_k - 1] / denom), 4
                    ),
                    f"mean_best_tanimoto_{mode}": round(
                        float(cum_tani_sum[_FULL][self.max_k - 1] / denom), 4
                    ),
                }
            ]
        )
        overall.to_csv(out_dir / "overall_summary.csv", index=False)
        print(f"\nFiles written to: {out_dir.resolve()}")

    def _print_summary(self, summary_rows, evaluated, cum_tani_sum) -> None:
        """Print the cumulative accuracy + Tanimoto table to the console."""
        denom = max(evaluated, 1)
        mode = self.config.rerank_mode
        mean_t = {t: float(cum_tani_sum[t][self.max_k - 1] / denom) for t in _TAGS}

        print("\n" + "=" * 96)
        print(
            f"RESULTS (evaluated {evaluated} spectra, samples={self.config.num_samples}, "
            f"T={self.config.temperature})"
        )
        print("=" * 96)
        print(
            f"  Mean BEST Tanimoto in top-{self.max_k} | "
            f"original: {mean_t[_ORIG]:.4f}   freq: {mean_t[_FREQ]:.4f}   "
            f"{mode}: {mean_t[_FULL]:.4f}\n"
        )
        print("  -- Cumulative top-k: ACCURACY (%) and MEAN BEST TANIMOTO --")
        print(f"  {'k':>4} | {'acc %':>10} {'tani':>8} | {'acc %':>10} {'tani':>8} | "
              f"{'acc %':>10} {'tani':>8}")
        for r in summary_rows:
            print(
                f"  {r['k']:>4} | "
                f"{r['topk_acc_original_%']:>10.4f} {r['cum_best_tani_original']:>8.4f} | "
                f"{r['topk_acc_frequency_%']:>10.4f} {r['cum_best_tani_frequency']:>8.4f} | "
                f"{r[f'topk_acc_{mode}_%']:>10.4f} {r[f'cum_best_tani_{mode}']:>8.4f}"
            )
        print("=" * 96)


def run_topk_rerank_evaluation(
    parameter_dict: ParameterDict, config: TopKRerankConfig
) -> "Any":
    """Convenience wrapper: build and run a :class:`TopKRerankEvaluator`.

    Args:
        parameter_dict: Model/hyper-parameter configuration.
        config: The evaluation run configuration.

    Returns:
        The per-k summary DataFrame.
    """
    return TopKRerankEvaluator(parameter_dict, config).run()


def _round_or_none(value: float) -> Optional[float]:
    """Round a float to 4 dp, mapping NaN to ``None`` for clean CSV output."""
    return round(value, 4) if not np.isnan(value) else None


def _iter_progress(iterable, show_progress: bool, **kwargs):
    """Wrap an iterable in tqdm if requested and available."""
    if show_progress:
        try:
            from tqdm.auto import tqdm

            return tqdm(iterable, **kwargs)
        except ImportError:
            pass
    return iterable
