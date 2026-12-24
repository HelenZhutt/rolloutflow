from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import find_packages, setup


setup(
    packages=find_packages(include=["rolloutflow", "rolloutflow.*"]),
    ext_modules=[
        Pybind11Extension(
            "rolloutflow._native",
            ["native/ring.cpp"],
            cxx_std=17,
            extra_compile_args=["-O3", "-DNDEBUG", "-Wall", "-Wextra"],
        )
    ],
    cmdclass={"build_ext": build_ext},
)
