"""Compatibility build for setup.py users. Project metadata lives in pyproject.toml."""

from glob import glob

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

setup(
    packages=["pyensmallen"],
    ext_modules=[
        Pybind11Extension(
            "pyensmallen._pyensmallen",
            sorted(glob("pyensmallen/*.cpp")),
            libraries=["armadillo"],
            cxx_std=17,
        )
    ],
    cmdclass={"build_ext": build_ext},
)
