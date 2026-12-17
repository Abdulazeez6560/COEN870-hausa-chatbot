# Dataset freeze and audit record — 17 December 2026

## Active dataset
- Active records: **49**.
- Supported answer records: **29**.
- Unsupported abstention-test records: **20**.
- Excluded: **S09**, removed from the active CSV at the project owner's direction.
- Exact `REVIEWED` status: **3** records.
- User-approved with independent Hausa review pending: **26** supported records.
- Draft translation review required: **20** unsupported records.

## Corrections made in this package
1. **C002**: source passage appears on handbook printed page 129 (PDF physical page 143). Updated `printed_page`, `source_page_verified` and `verified_handbook_pages` to 129.
2. **S07**: source passage appears on handbook printed page 67 (PDF physical page 81), section 6.5(iv). Updated page fields to 67 and set `evidence_status` to `supported` because the question asks when a grievance should be acknowledged. The source states five working days for acknowledgement and five working days for communication of intended action.

The source-audit notes were updated. Existing reviewer and answer-review statuses were preserved; no independent Hausa review is being claimed.

## Dataset caveat
The supplied CSV snapshot contained 50 rows, including S09. This package applies the freeze note by excluding S09, producing 49 active records. The 20 unsupported records remain in the dataset solely as abstention tests. The 29 supported answers are not all independently Hausa-reviewed.

## Experiment gate
The data is not sufficient for defensible supervised intent-model comparison under the strict exact-`REVIEWED` gate. No train/validation/test split or classifier metrics are reported. The prototype retrieves existing answer records and is separate from supervised intent classification.
