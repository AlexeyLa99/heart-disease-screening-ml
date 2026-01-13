# Heart Disease Screening (ML)

A machine-learning project for population-level heart disease screening.
The model outputs a **risk score** and applies a **decision rule** designed to minimize missed disease cases while keeping follow-up referrals manageable.

## What this project demonstrates
- Screening-oriented model selection (high sensitivity focus)
- Explicit decision rule / cutoff selection with clinical trade-offs
- Out-of-fold (cross-validation) evaluation to reduce overfitting risk
- Clear separation between statistical performance and clinical decision-making

## Model & pipeline
- Logistic Regression (regularized)
- Median imputation + standardization
- Class balancing for imbalanced medical data

## How it works
1. Train the final model on the full training set
2. Estimate performance using stratified cross-validation (OOF)
3. Choose a cutoff that prioritizes catching disease cases
4. Generate predictions for the test set:
   - `prob` = risk score
   - `bin_class` = binary decision from the cutoff

## Repository structure
- `src/part2/part2_run.py` – training + evaluation + prediction script
- `reports/` – written explanation and clinical considerations
- `outputs/` – generated prediction file (not included in the public repo)

## Running
```bash
pip install -r requirements.txt
python src/part2/part2_run.py
