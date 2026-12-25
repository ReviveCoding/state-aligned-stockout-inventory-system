# Separating censored sales from demand in inventory planning

Technical report · state-aligned-stockout-inventory-system

A sale records what could be supplied. When available stock limits sales, the observation gives a lower bound on demand. The M5 study evaluates recovery under controlled censoring and tests the inventory consequences of choosing forecasts subject to reliability constraints.

## Selection before confirmation

An initial 240-series cohort exposed a weakness in minimizing simulated cost without forecast constraints. A second deterministic cohort of 240 series starts at offset 240. The overlap check found no shared series. Keep calibration, validation and test origins separate.

The revised rule screens candidate models and scales for WAPE, worst-slice error, service level and interval sharpness on validation. Only feasible candidates compete on inventory cost. Sequential quantile calibration supplies uncertainty estimates, and correlated scenario paths support inventory decisions at consistent aggregation levels.

## Confirmation results

| Endpoint | Measurement |
| --- | ---: |
| Controlled censoring rows | 10,414 |
| Raw to recovered MAE | 6.3824 to 5.2522 |
| Raw to recovered signed bias | −6.3824 to −2.0196 |
| Selected router WAPE | 0.37977 |
| Empirical coverage of 80% intervals | 80.36% |
| Simulated fill rate | 94.61% |

The selected router reduced WAPE by 16.56% and simulated inventory cost by 18.17% versus the seasonal reference. Fill rate increased 0.103 percentage points. The interval-width ratio was 1.078, so the coverage result came with wider intervals. The cost win rate of 88.33% also leaves series for which the router did not win.

## Audit

Check the confirmation metrics and release report together. The distinct closed-loop replay records a cost increase of about 0.60% and a 14.85% reduction in lost sales. Its feedback changes subsequent observations. The 18.17% saving therefore belongs to the specified inventory comparison only. Reproduction requires the configured M5 archive. Artificial censoring supplies known demand for evaluation and cannot establish latent demand in an actual stockout.

## Source record

- [Project documentation at fbb540a32](https://github.com/ReviveCoding/state-aligned-stockout-inventory-system/blob/fbb540a3268f3fe03c062d693a866f389c694f58/README.md)
- [reports/m5_expanded_v2_confirmation/release_report.md](https://github.com/ReviveCoding/state-aligned-stockout-inventory-system/blob/fbb540a3268f3fe03c062d693a866f389c694f58/reports/m5_expanded_v2_confirmation/release_report.md)
- [reports/m5_expanded_v2_confirmation/metrics_summary.json](https://github.com/ReviveCoding/state-aligned-stockout-inventory-system/blob/fbb540a3268f3fe03c062d693a866f389c694f58/reports/m5_expanded_v2_confirmation/metrics_summary.json)
- [reports/m5_expanded_v2_confirmation/release_gate.json](https://github.com/ReviveCoding/state-aligned-stockout-inventory-system/blob/fbb540a3268f3fe03c062d693a866f389c694f58/reports/m5_expanded_v2_confirmation/release_gate.json)
- [VALIDATION_REPORT.md](https://github.com/ReviveCoding/state-aligned-stockout-inventory-system/blob/fbb540a3268f3fe03c062d693a866f389c694f58/VALIDATION_REPORT.md)
