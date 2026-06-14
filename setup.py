from setuptools import setup, find_packages

setup(
    name="data_analysis",
    version="0.1",
    description="data analysis with Meas_GUI project",
    author="Heng Wu",
    author_email="wuhenggcc@gmail.com",
    packages=find_packages(),  # List of package names within your project
    include_package_data=True,
    package_data={
        "data_analysis": ["constants/*.json"],
    },
    install_requires=[
        "numpy",
        "pandas",
        "scipy",
        "matplotlib",
    ],
    python_requires=">=3.10",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
