"""
Setup script for the DroneScale package.
"""

from pathlib import Path
from setuptools import find_packages, setup

HERE = Path(__file__).parent

README_PATH = HERE / "README.md"
README = README_PATH.read_text(encoding="utf-8") if README_PATH.exists() else ""

REQ_PATH = HERE / "requirements.txt"
REQUIREMENTS = (
    REQ_PATH.read_text(encoding="utf-8").splitlines()
    if REQ_PATH.exists()
    else ["numpy>=2.0.0", "scipy>=1.10.0", "matplotlib>=3.6.0", "pyyaml>=6.0"]
)

setup(
    name="dronescale",
    version="2.0.0",
    description=(
        "Fuzzy adaptive scaling of PSO-optimized PID controllers for quadrotor UAVs"
    ),
    long_description=README,
    long_description_content_type="text/markdown",
    author="Luis Adrian Silva Reyes",
    author_email="luis.silva19@tectijuana.edu.mx",
    url="https://github.com/Luissf1/DroneScale",
    license="MIT",
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.9",
    install_requires=[r for r in REQUIREMENTS if r and not r.startswith("#")],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
