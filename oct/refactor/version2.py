"""Leakage-free entry point for the growth-prediction analysis.

The rejected script is version2_invalidated.py. Executing that file stops
immediately and does not overwrite any result table. This file runs
leakage_free_pipeline.py.
"""

from leakage_free_pipeline import main

if __name__ == "__main__":
    main()
