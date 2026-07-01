"""
tests/conftest.py
------------------
Shared pytest fixtures.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest
from fpdf import FPDF

PAGE_1_TEXT = (
    "Stock Prediction Study Notes\n\n"
    "LSTM networks are a type of recurrent neural network well suited to "
    "sequential data such as historical stock prices. They use gated cells "
    "to retain long-term dependencies."
)
PAGE_2_TEXT = (
    "Evaluation Metrics\n\n"
    "Common metrics for stock price prediction include RMSE, MAE, and "
    "directional accuracy, which measures whether the predicted direction "
    "of price movement matches the actual direction."
)


@pytest.fixture
def sample_pdf(tmp_path) -> Path:
    """A small two-page PDF with real extractable text, for ingestion tests."""
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    pdf.add_page()
    pdf.multi_cell(0, 10, PAGE_1_TEXT)
    pdf.add_page()
    pdf.multi_cell(0, 10, PAGE_2_TEXT)

    path = tmp_path / "sample_notes.pdf"
    pdf.output(str(path))
    return path
