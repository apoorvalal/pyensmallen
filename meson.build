project('pyensmallen',
        ['cpp'],
        version: run_command(
          'python3',
          files('tools/get_version.py'),
          check: true
        ).stdout().strip(),
        default_options: ['cpp_std=c++17'])

py = import('python').find_installation(pure: false)
ensmallen_dep = dependency('ensmallen')
# Linux distributions ship armadillo.pc. The release environment uses
# ArmadilloConfig.cmake, whose package name is case sensitive.
armadillo_dep = dependency('armadillo', method: 'pkg-config', required: false)
if not armadillo_dep.found()
  armadillo_dep = dependency('Armadillo', method: 'cmake')
endif
# Some ensmallen CMake packages add OpenMP compiler flags without linking
# the runtime. Resolve the runtime explicitly or build serial implementations.
openmp_dep = dependency('openmp', language: 'cpp', required: false)
native_deps = [armadillo_dep, ensmallen_dep]
if openmp_dep.found()
  native_deps += [openmp_dep]
else
  add_project_arguments('-DENS_DONT_USE_OPENMP', '-DARMA_DONT_USE_OPENMP', language: 'cpp')
endif
pybind11_include = run_command(
  py,
  ['-c', 'import pybind11; print(pybind11.get_include())'],
  check: true
).stdout().strip()

py.extension_module('_pyensmallen',
    'pyensmallen/module.cpp',
    'pyensmallen/adaptive.cpp',
    'pyensmallen/descent.cpp',
    'pyensmallen/advanced.cpp',
    'pyensmallen/search.cpp',
    'pyensmallen/structured.cpp',
    'pyensmallen/matrix.cpp',
    'pyensmallen/multi.cpp',
    dependencies: native_deps,
    cpp_args: ['-I' + pybind11_include],
    install: true,
    install_dir: py.get_install_dir() / 'pyensmallen'
)

# Install Python sources separately
py.install_sources(
    [
        'pyensmallen/__init__.py',
        'pyensmallen/estimators.py',
        'pyensmallen/losses.py',
        'pyensmallen/gmm.py',
        'pyensmallen/autodiff.py',
    ],
    pure: false,
    subdir: 'pyensmallen'
)
