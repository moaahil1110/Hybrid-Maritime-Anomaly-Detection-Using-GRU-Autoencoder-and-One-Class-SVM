"""Run the frozen benchmark suite across real and synthetic maritime anomaly datasets.

Evaluates a trained model directory (and simple kinematic baselines) on:
  1. DTU Danish Waters — RAW live-thinned (600 s) AND 600 s interpolated, reported BOTH
     for all tracks AND excluding service vessels (AIS types 50-59: SAR / law enforcement).
  2. DTU Svalbard cable breach — tested both location-invariant (no context) and with
     unsupervised MaritimeContext (learned from normal Svalbard tracks, split by vessel),
     compared against the track-length baseline.
  3. Baltic held-out test vessels — three strictly separated synthetic suites (injected
     before thinning): Suite 1 Spoofing, Suite 2 Physics-valid Behavior, Suite 3 Dark Ships.

Always includes simple baselines: legacy physics rule, trapezoidal physics, turn-energy
(sum(|turn| * speed)), AE-only, directed multi-hour behavior, and full v2 3-channel scores.

Usage:  python scripts/run_benchmarks.py [--model-dir models/latest-model] [--out-json results/benchmarks.json]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from maritime_ad import config
from maritime_ad.benchmarks import (
    BEHAVIOR_PATTERNS,
    DARK_SHIP_PATTERNS,
    SPOOFING_PATTERNS,
    evaluate_binary_scores,
    inject_behavior_suite,
    inject_dark_ship_suite,
    inject_spoofing_suite,
    load_dtu_danish,
    load_dtu_svalbard,
)
from maritime_ad.context import MaritimeContext
from maritime_ad.data import (
    AMBIGUOUS,
    extract_gap_events,
    load_ais,
    make_windows,
    motion_features,
    sample_vessels,
    scale_windows,
    split_by_vessel,
    thin_tracks,
)
from maritime_ad.scoring import (
    EmpiricalCalibrator,
    all_step_reconstruction_score,
    combine_behavior_rarities,
    dark_ship_score,
    hybrid_score,
    multi_hour_behavior_features,
    physics_score,
    reconstruction_score,
    spoofing_step_scores,
    turn_energy_baseline,
)


def _score_tracks_dataset(
    points_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
    autoencoder,
    scaler,
    detector: dict,
    behavior_model,
    context_model,
    thin_step_s: float = 0.0,
    subset_mask: np.ndarray | None = None,
    name: str = "",
) -> dict:
    """Score a track-level labelled real dataset (DTU Danish or DTU Svalbard)."""
    df = thin_tracks(points_df, thin_step_s) if thin_step_s > 0 else points_df
    feats = motion_features(df)
    X, _, end_idx = make_windows(feats, return_end_indices=True)
    if len(X) == 0:
        return {"error": f"no scorable windows in {name}"}

    S = scale_windows(X, scaler)
    ae_last = reconstruction_score(autoencoder, S)
    ae_all = all_step_reconstruction_score(autoencoder, S)
    phys_leg = physics_score(X)
    spoof_v2 = spoofing_step_scores(feats)[end_idx]
    turn_e = turn_energy_baseline(X)

    hyb_leg = hybrid_score(
        ae_last, phys_leg, detector["reconstruction_threshold"], detector["physics_threshold"]
    )

    cal_ae = EmpiricalCalibrator.from_dict(detector["calibrators"]["behavior_ae"]) if "calibrators" in detector else None
    cal_mh = (
        EmpiricalCalibrator.from_dict(detector["calibrators"]["behavior_mh"])
        if "calibrators" in detector and detector["calibrators"].get("behavior_mh")
        else None
    )
    cal_turn = EmpiricalCalibrator.from_dict(detector["calibrators"]["behavior_turn"]) if cal_mh is not None else None
    cal_beh = EmpiricalCalibrator.from_dict(detector["calibrators"]["behavior"]) if "calibrators" in detector else None
    cal_spoof = EmpiricalCalibrator.from_dict(detector["calibrators"]["spoofing"]) if "calibrators" in detector else None

    if behavior_model is not None:
        mh_feats = multi_hour_behavior_features(feats, context=context_model)
        mh_raw = behavior_model.score(mh_feats[end_idx])
    else:
        mh_raw = None

    if cal_ae is not None and cal_beh is not None and cal_spoof is not None:
        ae_rar = cal_ae.rarity(ae_all)
        if mh_raw is not None and cal_mh is not None:
            beh_rar = cal_beh.rarity(combine_behavior_rarities(ae_rar, cal_mh.rarity(mh_raw), cal_turn.rarity(turn_e)))
        else:
            beh_rar = cal_beh.rarity(ae_rar)
        spoof_rar = cal_spoof.rarity(spoof_v2)
        v2_combined = np.maximum(spoof_rar, beh_rar)
    else:
        beh_rar = ae_all
        v2_combined = hyb_leg

    # Aggregate window scores per track_id (mmsi column holds track_id)
    win_tids = feats["mmsi"].to_numpy()[end_idx]
    score_cols = {
        "physics_legacy": phys_leg,
        "spoofing_v2": spoof_v2,
        "turn_energy_baseline": turn_e,
        "ae_last_step": ae_last,
        "ae_all_step": ae_all,
        "hybrid_legacy": hyb_leg,
        "behavior_v2": beh_rar,
        "v2_combined": v2_combined,
    }
    if mh_raw is not None:
        score_cols["multi_hour_directed"] = mh_raw

    win_df = pd.DataFrame({"track_id": win_tids, **score_cols})
    # Track-level score: max window score per track
    agg = win_df.groupby("track_id", sort=False).max().reset_index()
    # Add track length baseline (number of scorable windows)
    counts = win_df.groupby("track_id", sort=False).size().rename("track_length_baseline").reset_index()
    agg = agg.merge(counts, on="track_id").merge(tracks_df, on="track_id", how="inner")

    if subset_mask is not None:
        allowed = set(tracks_df.loc[subset_mask, "track_id"].tolist())
        agg = agg[agg["track_id"].isin(allowed)].reset_index(drop=True)

    y = agg["is_abnormal"].to_numpy()
    vids = agg["real_mmsi"].to_numpy()
    out = {
        "scorable_tracks": int(len(agg)),
        "abnormal_tracks": int((y > 0).sum()),
        "models": {},
    }
    for col in list(score_cols.keys()) + ["track_length_baseline"]:
        out["models"][col] = evaluate_binary_scores(
            y, agg[col].to_numpy(), vessel_ids=vids, far_targets=(0.01, 0.05, 0.10), n_boot=200
        )
    return out


def main():
    parser = argparse.ArgumentParser(description="Run frozen maritime anomaly benchmarks.")
    parser.add_argument("--model-dir", type=Path, default=config.MODEL_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=config.REPO_ROOT / "data" / "benchmarks")
    parser.add_argument("--baltic-csv", type=Path, default=config.DATA_CSV)
    parser.add_argument("--svalbard-max-normal", type=int, default=3000,
                        help="cap normal Svalbard tracks for fast repeatable evaluation (default: 3000)")
    parser.add_argument("--eval-samples", type=int, default=120_000)
    parser.add_argument("--out-json", type=Path, default=config.RESULTS_DIR / "benchmarks.json")
    args = parser.parse_args()

    scaler = joblib.load(args.model_dir / config.SCALER_FILE)
    autoencoder = tf.keras.models.load_model(args.model_dir / config.AUTOENCODER_FILE)
    detector = json.loads((args.model_dir / config.DETECTOR_CONFIG_FILE).read_text())
    beh_path = args.model_dir / config.BEHAVIOR_MODEL_FILE
    behavior_model = joblib.load(beh_path) if beh_path.exists() else None
    ctx_path = args.model_dir / config.CONTEXT_MODEL_FILE
    base_context = joblib.load(ctx_path) if ctx_path.exists() else None
    train_cfg = json.loads((args.model_dir / config.TRAINING_CONFIG_FILE).read_text())
    seed = int(train_cfg.get("seed", config.SEED))
    thin_step_s = float(train_cfg.get("thin_step_s", 0.0))

    report: dict = {"model_dir": str(args.model_dir), "training_config": train_cfg}

    # 1. DTU Danish Waters (zero-shot, context=None — no fitting spatial hubs on ground-truth labels!)
    dtu_dir = args.benchmarks_dir / "dtu_danish"
    if (dtu_dir / "raw.pkl").exists() and (dtu_dir / "raw_info.pkl").exists():
        pts_raw, tr_raw = load_dtu_danish(dtu_dir / "raw.pkl", dtu_dir / "raw_info.pkl")
        report["dtu_danish_raw_thinned600_all"] = _score_tracks_dataset(
            pts_raw, tr_raw, autoencoder, scaler, detector, behavior_model, None,
            thin_step_s=600.0, name="dtu_raw_all",
        )
        report["dtu_danish_raw_thinned600_no_service"] = _score_tracks_dataset(
            pts_raw, tr_raw, autoencoder, scaler, detector, behavior_model, None,
            thin_step_s=600.0, subset_mask=(~tr_raw["is_service_vessel"]).to_numpy(), name="dtu_raw_no_service",
        )
        print("DTU Danish (raw, thinned 600s, zero-shot) done.")

    if (dtu_dir / "interp600.pkl").exists() and (dtu_dir / "interp600_info.pkl").exists():
        pts_i, tr_i = load_dtu_danish(dtu_dir / "interp600.pkl", dtu_dir / "interp600_info.pkl")
        report["dtu_danish_interp600_all"] = _score_tracks_dataset(
            pts_i, tr_i, autoencoder, scaler, detector, behavior_model, None,
            thin_step_s=0.0, name="dtu_interp600_all",
        )
        report["dtu_danish_interp600_no_service"] = _score_tracks_dataset(
            pts_i, tr_i, autoencoder, scaler, detector, behavior_model, None,
            thin_step_s=0.0, subset_mask=(~tr_i["is_service_vessel"]).to_numpy(), name="dtu_interp600_no_service",
        )
        print("DTU Danish (interp600, zero-shot) done.")

    # 2. DTU Svalbard cable breach (with and without learned Svalbard context)
    sval_dir = args.benchmarks_dir / "dtu_svalbard"
    if (sval_dir / "formatted_trajectories.pkl").exists():
        pts_sv, tr_sv = load_dtu_svalbard(
            sval_dir / "formatted_trajectories.pkl",
            sval_dir / "df_ships.json",
            max_normal_tracks=args.svalbard_max_normal,
            seed=seed,
        )
        if len(pts_sv) > 0 and (tr_sv["is_abnormal"] > 0).any():
            # Fit context strictly on normal vessels (never include abnormal vessels' MMSIs in context or exclude them from eval!)
            abn_mmsis = set(tr_sv.loc[tr_sv["is_abnormal"] > 0, "real_mmsi"].unique().tolist())
            norm_mmsis = np.array([m for m in tr_sv["real_mmsi"].unique() if m not in abn_mmsis])
            rng = np.random.default_rng(seed)
            ctx_mmsis = set(rng.choice(norm_mmsis, size=max(1, len(norm_mmsis) // 2), replace=False).tolist())
            sval_ctx = MaritimeContext.fit(pts_sv[pts_sv["real_mmsi"].isin(ctx_mmsis)])
            eval_mask = (~tr_sv["real_mmsi"].isin(ctx_mmsis)).to_numpy()

            report["dtu_svalbard_no_context"] = _score_tracks_dataset(
                pts_sv, tr_sv, autoencoder, scaler, detector, behavior_model, None,
                thin_step_s=600.0, subset_mask=eval_mask, name="svalbard_no_ctx",
            )
            report["dtu_svalbard_with_context"] = _score_tracks_dataset(
                pts_sv, tr_sv, autoencoder, scaler, detector, behavior_model, sval_ctx,
                thin_step_s=600.0, subset_mask=eval_mask, name="svalbard_with_ctx",
            )
            print("DTU Svalbard done.")

    # 3. Baltic unseen test vessels — 3 separated synthetic suites
    if args.baltic_csv.exists():
        bal = sample_vessels(load_ais(args.baltic_csv), train_cfg.get("sample_vessels", 1.0), seed=seed)
        _, _, df_test_raw = split_by_vessel(bal, seed=seed)
        del bal
        rng = np.random.default_rng(seed)

        cal_spoof = EmpiricalCalibrator.from_dict(detector["calibrators"]["spoofing"])
        cal_ae = EmpiricalCalibrator.from_dict(detector["calibrators"]["behavior_ae"])
        cal_mh = EmpiricalCalibrator.from_dict(detector["calibrators"]["behavior_mh"]) if detector["calibrators"].get("behavior_mh") else None
        cal_turn = EmpiricalCalibrator.from_dict(detector["calibrators"]["behavior_turn"]) if cal_mh else None
        cal_beh = EmpiricalCalibrator.from_dict(detector["calibrators"]["behavior"])
        cal_dark = EmpiricalCalibrator.from_dict(detector["calibrators"]["dark_ship"])
        ch_thr = detector.get("channel_rarity_thresholds") or {}

        def _at_threshold(y_arr, s_arr, thr_val, pat_names):
            if thr_val is None:
                return None
            y_arr = np.asarray(y_arr)
            flagged = np.asarray(s_arr) >= float(thr_val)
            pos = y_arr > 0
            neg = y_arr == 0
            by_pat = {}
            for idx, pname in enumerate(pat_names, start=1):
                m = y_arr == idx
                if m.any():
                    by_pat[pname] = float(flagged[m].mean())
            return {
                "threshold": float(thr_val),
                "recall": float(flagged[pos].mean()) if pos.any() else None,
                "actual_far": float(flagged[neg].mean()) if neg.any() else None,
                "recall_by_pattern": by_pat,
            }

        def _sample_whole_vessels(df_in, max_rows, seed_off):
            vessels = df_in["mmsi"].unique()
            if len(df_in) <= max_rows or len(vessels) <= 10:
                return df_in
            vrng = np.random.default_rng(seed + seed_off)
            order = vrng.permutation(vessels)
            counts = df_in.groupby("mmsi").size()
            chosen, total = [], 0
            for v in order:
                c = int(counts[v])
                if chosen and total + c > max_rows * 1.15:
                    break
                chosen.append(v)
                total += c
            return df_in[df_in["mmsi"].isin(chosen)].reset_index(drop=True)

        # Suite 1: Spoofing (whole-vessel sampling keeps FA/vessel-day and TTD unbiased!)
        sub1 = _sample_whole_vessels(df_test_raw, args.eval_samples, 100)
        inj1 = inject_spoofing_suite(sub1, segments_per_1000=5.0, seed=seed + 10)
        if thin_step_s > 0:
            inj1 = thin_tracks(inj1, thin_step_s)
        f1 = motion_features(inj1)
        X1, y1, e1 = make_windows(f1, return_end_indices=True)
        k1 = y1 != AMBIGUOUS
        X1, y1, e1 = X1[k1], y1[k1], e1[k1]
        v1, t1 = f1["mmsi"].to_numpy()[e1], f1["timestamp"].to_numpy()[e1]
        sp1_rar = cal_spoof.rarity(spoofing_step_scores(f1)[e1])
        sp1_rep = evaluate_binary_scores(y1, sp1_rar, SPOOFING_PATTERNS, v1, t1, n_boot=100)
        sp1_rep["at_shipped_threshold"] = _at_threshold(y1, sp1_rar, ch_thr.get("spoofing"), SPOOFING_PATTERNS)
        report["baltic_suite1_spoofing"] = {
            "spoofing_v2": sp1_rep,
            "physics_legacy": evaluate_binary_scores(y1, physics_score(X1), SPOOFING_PATTERNS, v1, t1, n_boot=100),
            "hybrid_legacy": evaluate_binary_scores(
                y1,
                hybrid_score(reconstruction_score(autoencoder, scale_windows(X1, scaler)), physics_score(X1),
                             detector["reconstruction_threshold"], detector["physics_threshold"]),
                SPOOFING_PATTERNS, v1, t1, n_boot=100,
            ),
        }

        # Suite 2: 100% Physics-valid Behavior (whole-vessel sampling)
        sub2 = _sample_whole_vessels(df_test_raw, args.eval_samples, 200)
        inj2 = inject_behavior_suite(sub2, segments_per_1000=3.0, seed=seed + 20)
        if thin_step_s > 0:
            inj2 = thin_tracks(inj2, thin_step_s)
        f2 = motion_features(inj2)
        X2, y2, e2 = make_windows(f2, return_end_indices=True)
        k2 = y2 != AMBIGUOUS
        X2, y2, e2 = X2[k2], y2[k2], e2[k2]
        v2, t2 = f2["mmsi"].to_numpy()[e2], f2["timestamp"].to_numpy()[e2]
        S2 = scale_windows(X2, scaler)
        ae2 = all_step_reconstruction_score(autoencoder, S2)
        mh2 = behavior_model.score(multi_hour_behavior_features(f2, context=base_context)[e2]) if behavior_model else np.zeros(len(X2))
        turn2 = turn_energy_baseline(X2)
        beh2 = cal_beh.rarity(
            combine_behavior_rarities(cal_ae.rarity(ae2), cal_mh.rarity(mh2), cal_turn.rarity(turn2))
            if cal_mh else cal_ae.rarity(ae2)
        )
        beh2_rep = evaluate_binary_scores(y2, beh2, BEHAVIOR_PATTERNS, v2, t2, n_boot=100)
        beh2_rep["at_shipped_threshold"] = _at_threshold(y2, beh2, ch_thr.get("behavior"), BEHAVIOR_PATTERNS)
        report["baltic_suite2_behavior"] = {
            "behavior_v2": beh2_rep,
            "ae_all_step": evaluate_binary_scores(y2, ae2, BEHAVIOR_PATTERNS, v2, t2, n_boot=100),
            "multi_hour_directed": evaluate_binary_scores(y2, mh2, BEHAVIOR_PATTERNS, v2, t2, n_boot=100),
            "turn_energy_baseline": evaluate_binary_scores(y2, turn2, BEHAVIOR_PATTERNS, v2, t2, n_boot=100),
            "physics_legacy": evaluate_binary_scores(y2, physics_score(X2), BEHAVIOR_PATTERNS, v2, t2, n_boot=100),
        }

        # Suite 3: Dark Ships (injected BEFORE thinning, consistent with Suites 1 & 2)
        inj3 = inject_dark_ship_suite(df_test_raw, gaps_per_vessel=0.6, seed=seed + 30)
        if thin_step_s > 0:
            inj3 = thin_tracks(inj3, thin_step_s)
        gaps3 = extract_gap_events(inj3, context=base_context)
        if len(gaps3) > 0:
            dk3_rar = cal_dark.rarity(dark_ship_score(gaps3))
            dk3_y = gaps3["label"].to_numpy()
            dk3_rep = evaluate_binary_scores(
                dk3_y, dk3_rar, DARK_SHIP_PATTERNS,
                gaps3["mmsi"].to_numpy(), gaps3["end_time"].to_numpy(), n_boot=100,
            )
            dk3_rep["at_shipped_threshold"] = _at_threshold(dk3_y, dk3_rar, ch_thr.get("dark_ship"), DARK_SHIP_PATTERNS)
            report["baltic_suite3_dark_ship"] = {"dark_ship_v2": dk3_rep}
        print("Baltic 3-suite evaluation done.")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print("Full benchmark report saved to", args.out_json)


if __name__ == "__main__":
    main()
