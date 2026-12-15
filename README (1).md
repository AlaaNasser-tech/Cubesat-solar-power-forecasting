README
 · MD
CubeSat solar power and space weather (May 2024)

Team HELIOS: Ahmed Emad El-Din Ahmed, Alaa Nasser Gamal Abbas, Ehdaa Mohamed Ali El-Sayed

Folder layout
Raw Data/
    RAW_Satellite_Power_Panel1_Panel2_May2024.csv
    All_spaceweather_5M.xlsx
DataCleaning_Preprocessing.py
FeatureEngineering.py
FeatureAblation.py
ModelDevelopment.py
Evaluation_Stats.py
EclipseTimingCheck.py
SP_BonusAnalysis.py
Decision_Log.md
requirements.txt

processed_data/ and outputs/figures/ are created by the scripts.

How to run
pip install -r requirements.txt
python DataCleaning_Preprocessing.py
python FeatureEngineering.py
python FeatureAblation.py
python ModelDevelopment.py
python Evaluation_Stats.py
python EclipseTimingCheck.py
python SP_BonusAnalysis.py

Run them in this order, each script reads files written by the previous ones. Tested with Python 3.10+. Needs matplotlib 3.9+ and scikit-learn 1.4+.

If you re-run everything, delete the old files in outputs/figures/ first so that no outdated figure remains.

What each script does
Script	Purpose
DataCleaning_Preprocessing.py	Data understanding, cleaning, integration to a 5-min grid
FeatureEngineering.py	Orbit-phase, lag, rolling and space-weather features; feature selection; complexity numbers
FeatureAblation.py	Compares feature sets on the validation data
ModelDevelopment.py	Baselines, Ridge, HistGBDT, MLP, Random Forest; chronological split and tuning
Evaluation_Stats.py	Test metrics, block-bootstrap intervals, Diebold-Mariano tests, error by condition
EclipseTimingCheck.py	When eclipse entry and exit happen within the orbit
SP_BonusAnalysis.py	Space weather vs solar power (bonus)
Main outputs
processed_data/ : cleaned data, engineered features, model predictions, metric and test tables (csv)
outputs/figures/ : all figures used in the presentation
Decision_Log.md : technical decisions, alternatives, reasons and limitations