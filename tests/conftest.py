"""Pytest configuration for the NCI Analyzer test suite."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# MoleditPy runs on PySide6; keep pytest-qt and matplotlib on PySide6 even
# when PyQt6 is also installed or QT_API/PYTEST_QT_API points elsewhere.
os.environ["PYTEST_QT_API"] = "pyside6"
os.environ["QT_API"] = "pyside6"
