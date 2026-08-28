import sqlite3, pandas as pd
conn=sqlite3.connect('generalization_project.db')
pd.read_sql('SELECT*FROM calibration_curve',conn).to_csv('calibration_curve.csv',index=False)