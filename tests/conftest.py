# -*- coding: utf-8 -*-
"""Menempatkan folder src ke jalur impor agar paket krl_ds bisa diuji tanpa pemasangan (pytest -q)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
