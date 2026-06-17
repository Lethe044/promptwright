from setuptools import setup, find_packages

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="promptwright",
    version="1.0.0",
    author="Lethe044",
    description="LLM-powered synthetic dataset generator for fine-tuning and benchmarking",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Lethe044/promptwright",
    packages=find_packages(exclude=["tests*", "examples*"]),
    python_requires=">=3.9",
    install_requires=[
        "anthropic>=0.25.0",
    ],
    entry_points={
        "console_scripts": [
            "promptwright=promptwright.cli:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
    ],
    keywords="llm dataset synthetic fine-tuning nlp ai machine-learning",
)
