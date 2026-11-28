"""Salary-vs-grade regression with SVR, decision trees and random forests.

The interesting part of this dataset is not the models, it's how little data
there is (12 rows) and how fast salary grows with grade (~235x from grade 1
to 13). Most of the code here is about evaluating fairly under those limits.
"""

from .data import GRADE_COL, SALARY_COL, load_data
from .models import MODEL_NAMES, build_model

__all__ = ["load_data", "build_model", "MODEL_NAMES", "GRADE_COL", "SALARY_COL"]
__version__ = "1.0.0"
