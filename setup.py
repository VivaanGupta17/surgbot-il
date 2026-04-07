"""
Setup configuration for surgbot-il.

Install:
    pip install -e .          # Minimal install
    pip install -e ".[dev]"   # With development tools
    pip install -e ".[sim]"   # With simulation backends
    pip install -e ".[vla]"   # With VLA dependencies (HuggingFace Transformers)
    pip install -e ".[all]"   # All optional dependencies
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt", "r") as f:
    # Extract non-comment, non-empty lines for install_requires
    install_requires = [
        line.strip()
        for line in f
        if line.strip() and not line.startswith("#") and not line.startswith("#")
        and not line.startswith("# ")
    ]

# Filter out comment lines and optional dependencies
install_requires = [
    r for r in install_requires
    if r and not r.startswith("#")
    and "mujoco" not in r
    and "surrol" not in r
    and "pybullet" not in r
    and "transformers" not in r
    and "xformers" not in r
    and "flash-attn" not in r
]

setup(
    name="surgbot-il",
    version="0.1.0",
    author="SurgBot-IL Contributors",
    description=(
        "Imitation learning for surgical robot task automation: "
        "BC, DAgger, Diffusion Policy, and VLA models on JIGSAWS"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/surgbot-il",
    packages=find_packages(exclude=["tests*", "docs*", "scripts*"]),
    python_requires=">=3.9",
    install_requires=install_requires,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "ruff>=0.1.0",
            "mypy>=1.5.0",
            "ipython>=8.0.0",
            "imageio[ffmpeg]>=2.31.0",
        ],
        "sim": [
            "mujoco>=3.0.0",
            "dm-control>=1.0.0",
            "pybullet>=3.2.5",
        ],
        "vla": [
            "transformers>=4.35.0",
            "tokenizers>=0.15.0",
        ],
        "all": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "ruff>=0.1.0",
            "imageio[ffmpeg]>=2.31.0",
            "transformers>=4.35.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "surgbot-train=scripts.train:main",
            "surgbot-eval=scripts.evaluate:main",
            "surgbot-demo=scripts.demo:main",
        ]
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
    ],
    keywords=(
        "imitation learning, surgical robotics, diffusion policy, "
        "JIGSAWS, behavioral cloning, VLA, da Vinci"
    ),
)
