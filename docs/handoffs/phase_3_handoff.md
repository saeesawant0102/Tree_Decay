# Phase 3 handoff for Aashka — 2026-12-11

## Scope and status

This handoff records work available for Phase 4, not a claim that the full research system or every Phase 3 task is complete. All verification so far is synthetic; there are no real-data results. The system prioritises arborist inspection and does not certify tree safety.

- Classical fold-local sound selection, Mahalanobis, 4→2→4 classical autoencoder, unentangled score, strict percentile calibration and eight-direction sensitivity audit are available in `treescreen.anomaly`. The classical CLI `scripts/04_run_classical_anomaly.py` can consume C1 splits and validated C2 tables. Its score CSV identifies train, test and unassigned trees; use only the relevant held-out partition for evaluation.
- Spatial split validation requires the CLI's `--features-dir` and `--splits` mode. Raw `--views` / `--train-ids` mode has no test partition and leaves group separation to the caller; it is not sufficient by itself for held-out evaluation.
- B1 logistic regression and B2 histogram-boosting/random-forest ensemble, provisional median aggregation and a fold runner are available. `scripts/06_run_baselines.py` exports held-out predictions only. See `docs/baselines.md` for explicit flags, assumptions, sampling weights and exclusions.
- The dynamic gate, fixed quantum encoding, rotation/loss/shot utilities and four-qubit unentangled control are available. See `docs/quantum_gate_handoff.md` for interfaces and provisional choices.
- **QAE/M4 is unavailable:** the variational gate topology is not specified by the project source. No QAE training, quantum advantage or primary M4-vs-M2 comparison is claimed. Obtain a concrete circuit design and validate it separately before implementing or reporting M4. Analytic and finite-shot control results are simulator results, not hardware results.

## Before using these components

1. Set up Python 3.11, install the pinned requirements and `pip install --no-deps -e .`; run `python scripts/00_check_env.py` and `python -m pytest -m "not real_data and not slow"`.
2. Acquire and validate the actual dataset under the Phase 4 protocol; select the learned segmentation backend. The Phase 2 colour-threshold backend is synthetic-only. Resolve tomography quality flags and ambiguities explicitly; missing or ambiguous scans must not be treated as sound.
3. Fit every scaler, detector, calibration distribution, baseline and other learned transform within each relevant outer **and inner** training partition. Validate tree and geographic group separation for every fold. Do not reuse globally fitted scores. Direct construction of `SoundViewSet` bypasses its data provenance checks; use the validated table constructor.
4. Fix and document research choices before evaluation: sound and calibration policies, aggregation/covariates, hyperparameter budgets, gate input scale and detachment, calibration, metrics and hypothesis protocol. Defaults in the code are engineering assumptions, not scientific facts. B1/B2 outputs are not calibrated probabilities merely because they lie in [0,1].
5. Complete Phase 4 nested tuning, real-data feature validation, calibration, evaluation, uncertainty and inspection ranking. B0 remains unavailable until a genuine visual-rating source is identified; M4 remains unavailable until a QAE design is specified and implemented.

## Interfaces and open limitations

See `docs/anomaly_interface.md`, `docs/baselines.md`, and `docs/quantum_gate_handoff.md` for signatures and examples. The single-fold runners are building blocks, not a nested-CV orchestrator; they do not persist a reusable fitted model artifact. B1/B2 categorical covariate encoding, tuning and calibration remain Phase 4 work. Inspect split manifests, data provenance, exclusions, seeds and input hashes for every run. DR-31 and other methodological decisions remain research decisions; no inferred implementation choice is evidence of agreement or real-world validity.
