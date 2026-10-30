# setup.py
import os
import sys
from pathlib import Path
import pybind11
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

class BuildExt(build_ext):
    def build_extensions(self):
        ct = self.compiler.compiler_type
        compileOptions = []
        linkOptions = []
        # std::async needs no OpenMP. Default to the portable serial pragma
        # fallback; explicit opt-in requires the platform's OpenMP runtime.
        openmp = os.environ.get('L0L2_USE_OPENMP', 'OFF').upper() in {'ON', '1', 'TRUE'}
        if ct == 'msvc':
            compileOptions.append('/bigobj')
            if openmp:
                compileOptions.append('/openmp')
        elif sys.platform == 'darwin':
            if openmp:
                prefix = os.environ.get('OPENMP_PREFIX')
                if not prefix:
                    raise RuntimeError('Set OPENMP_PREFIX to your libomp installation, or disable L0L2_USE_OPENMP')
                compileOptions.extend(['-Xpreprocessor', '-fopenmp', '-I' + str(Path(prefix) / 'include')])
                linkOptions.extend(['-L' + str(Path(prefix) / 'lib'),
                                    '-Wl,-rpath,' + str(Path(prefix) / 'lib'), '-lomp'])
        else:
            compileOptions.append('-pthread')
            linkOptions.append('-pthread')
            if openmp:
                compileOptions.append('-fopenmp')
                linkOptions.append('-fopenmp')
            
        for ext in self.extensions:
            if not ext.extra_compile_args:
                ext.extra_compile_args = []
            ext.extra_compile_args.extend(compileOptions)
            
            if not ext.extra_link_args:
                ext.extra_link_args = []
            ext.extra_link_args.extend(linkOptions)            
            
        super().build_extensions()

CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))
EIGEN3_INCLUDE_DIR = os.environ.get('EIGEN3_INCLUDE_DIR')
if not EIGEN3_INCLUDE_DIR:
    EIGEN3_INCLUDE_DIR = next((str(path) for path in (
        Path('/usr/include/eigen3'), Path('/usr/local/include/eigen3'),
        Path('/opt/homebrew/include/eigen3')) if (path / 'Eigen' / 'Core').is_file()), None)
if not EIGEN3_INCLUDE_DIR or not (Path(EIGEN3_INCLUDE_DIR) / 'Eigen' / 'Core').is_file():
    raise RuntimeError('Install Eigen >= 3.4 and set EIGEN3_INCLUDE_DIR to the directory containing Eigen/Core')
  
__version__ = "0.1.0"

ext_modules = [
    Pybind11Extension(
        "l0l2", 
        sources=["python/pybindwrapper.cpp", "python/spca_common.cpp",
                 "python/spca_float.cpp", "python/spca_double.cpp", "python/solver_enums.cpp"]
                + [f"python/solver_{group}_{precision}.cpp"
                   for group in ("diagnostics", "point", "path", "otr", "bb")
                   for precision in ("float", "double")],
        include_dirs=[pybind11.get_include(), CURRENT_DIR, EIGEN3_INCLUDE_DIR],
        language='c++',
        cxx_std='latest' if os.name == 'nt' else 23,
        define_macros = ([('_CRT_SECURE_NO_WARNINGS', None), ('_SILENCE_ALL_CXX23_DEPRECATION_WARNINGS', None)]
                         if os.name == 'nt' else []),
    ),
]

setup(
    name='l0l2',
    version=__version__,
    author='Dr. Mamadou Thiao',
    author_email='mamadou.thiao@gmail.com',
    maintainer='Dr. Mamadou Thiao',
    maintainer_email='mamadou.thiao@gmail.com',
    description='l0l2 sparse modeling solver pybind11 package',
    license = 'Boost Software License - Version 1.0 - August 17th, 2003',
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExt},
    python_requires=">=3.13",
    install_requires=['numpy>=1.26'],
)
