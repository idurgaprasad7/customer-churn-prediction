"""Run the full pipeline: clean -> SQL analysis -> models."""
import runpy
for step in ["src/01_load_and_clean.py", "src/02_sql_analysis.py", "src/03_model.py"]:
    print(f"\n### {step}")
    runpy.run_path(step, run_name="__main__")
