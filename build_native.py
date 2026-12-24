"""Build the optional C++ module in-place (Linux/macOS)."""
import pathlib
import sysconfig
import subprocess
import os
import sys
import pybind11

root = pathlib.Path(__file__).resolve().parent
out = root / "rolloutflow" / ("_native" + sysconfig.get_config_var("EXT_SUFFIX"))
cmd = [os.environ.get("CXX", "c++"), "-O3", "-DNDEBUG", "-Wall", "-Wextra",
       "-std=c++17", "-shared", "-fPIC",
       "-I" + pybind11.get_include(), "-I" + sysconfig.get_path("include"),
       str(root / "native/ring.cpp"), "-o", str(out)]
if sys.platform == "darwin":
    cmd += ["-undefined", "dynamic_lookup"]
subprocess.run(cmd, check=True)
print(out)
