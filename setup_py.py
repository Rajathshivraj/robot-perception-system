"""
Setup script for Robotics Perception & ML Projects package.
"""

from setuptools import setup, find_packages
import os

# Read long description from README
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

# Package metadata
setup(
    name="robotics-ml-projects",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Robotics Perception and Machine Learning Projects Collection",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/robotics-ml-projects",
    project_urls={
        "Bug Tracker": "https://github.com/yourusername/robotics-ml-projects/issues",
        "Documentation": "https://github.com/yourusername/robotics-ml-projects/docs",
        "Source Code": "https://github.com/yourusername/robotics-ml-projects",
    },
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.7.0",
            "flake8>=6.1.0",
            "mypy>=1.5.0",
            "sphinx>=7.1.0",
            "sphinx-rtd-theme>=1.3.0",
        ],
        "gpu": [
            "cupy-cuda11x>=12.2.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "yolo-detect=scripts.yolo_detect:main",
            "astar-plan=scripts.astar_plan:main",
            "anomaly-detect=scripts.anomaly_detect:main",
            "federated-train=scripts.federated_train:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.yaml", "*.json", "*.txt"],
    },
    zip_safe=False,
    keywords=[
        "robotics",
        "machine-learning",
        "deep-learning",
        "computer-vision",
        "path-planning",
        "object-detection",
        "anomaly-detection",
        "federated-learning",
        "pytorch",
        "yolov8",
    ],
)