"""Rebuild the private native backends from the locally archived training source.

Run with .release-venv Python after dependency archives have been unpacked into
build/developer. No remote training or public release files are changed.
"""
from pathlib import Path
import os
import shutil
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT/'build/developer'
COMPILER = ROOT/'build/offline/compiler-cache/downloads/gcc/x86_64/15.2.0posix-13.0.0-msvcrt-r6/mingw64/bin'


def main():
    source = BUILD/'katagomo-source'
    if not source.exists():
        shutil.copytree(ROOT/'output/training_zero_20260911/KataGomo-44dbaa4375f724b0de68e9f70bb497e1b5b7eb6a',source,
                        ignore=shutil.ignore_patterns('.git','__pycache__'))
        with tarfile.open(ROOT/'output/training_multi_20260911/native_source_multi.tar.gz') as tar:
            for name in ('cpp/core/config.h','cpp/game/boardhistory.cpp'):
                (source/name).write_bytes(tar.extractfile('source/'+name).read())
    for rel in ('core/mainargs.cpp','dataio/homedata.cpp'):
        path = source/'cpp'/rel; data = path.read_bytes()
        if b'#include <locale>' not in data:
            path.write_bytes(b'#include <locale>\n'+data)
    path = source/'cpp/command/match.cpp'
    path.write_bytes(path.read_bytes().replace(b'#if defined(_MSC_VER)',b'#if defined(_WIN32)'))
    path = source/'cpp/CMakeLists.txt'; text = path.read_text()
    if 'target_link_libraries(katago shlwapi shell32 ws2_32)' not in text:
        text += '\nif(MINGW)\n target_link_libraries(katago shlwapi shell32 ws2_32)\n target_link_options(katago PRIVATE -Wl,--stack,33554432)\nendif()\n'
    # GCC 15 MinGW AVX return-value alignment faults were reproduced in Eigen packet()
    # and OpenCL tuner host code. SSE2 host code keeps GPU kernels fully accelerated.
    if 'COMPILE_OPTIONS "-mno-avx;-mno-avx2;-mno-fma"' not in text:
        text += '\nif(MINGW)\n set_source_files_properties(neuralnet/eigenbackend.cpp neuralnet/opencltuner.cpp PROPERTIES COMPILE_OPTIONS "-mno-avx;-mno-avx2;-mno-fma")\nendif()\n'
    path.write_text(text)
    env = os.environ.copy(); env['PATH'] = str(COMPILER)+os.pathsep+str(ROOT/'.release-venv/Scripts')+os.pathsep+env['PATH']
    cmake = str(ROOT/'.release-venv/Scripts/cmake.exe')
    common = [cmake,'-S',str(source/'cpp'),'-G','Ninja','-DCMAKE_BUILD_TYPE=Release',
              '-DCMAKE_CXX_COMPILER='+str(COMPILER/'g++.exe'),'-DCMAKE_C_COMPILER='+str(COMPILER/'gcc.exe'),
              '-DNO_GIT_REVISION=1','-DUSE_AVX2=1','-DCMAKE_POLICY_VERSION_MINIMUM=3.5',
              '-DZLIB_INCLUDE_DIR='+str(BUILD/'zlib-1.3.1'),'-DZLIB_LIBRARY='+str(BUILD/'zlib-build/libzlibstatic.a'),
              '-DCMAKE_CXX_FLAGS=-I"'+str(BUILD/'zlib-build')+'" -DLITTLE_ENDIAN=1234 -DBIG_ENDIAN=4321 -DBYTE_ORDER=1234',
              '-DCMAKE_EXE_LINKER_FLAGS=-static-libgcc -static-libstdc++']
    for mode in ('eigen','opencl'):
        args = common+['-B',str(BUILD/mode),'-DUSE_BACKEND='+mode.upper()]
        if mode == 'eigen': args += ['-DEIGEN3_INCLUDE_DIRS='+str(BUILD/'eigen-3.4.0')]
        else: args += ['-DOpenCL_INCLUDE_DIR='+str(BUILD/'OpenCL-Headers-2024.10.24'),'-DOpenCL_LIBRARY=C:/Windows/System32/OpenCL.dll']
        subprocess.run(args,env=env,check=True)
        subprocess.run([cmake,'--build',str(BUILD/mode),'--target','katago','--parallel','4'],env=env,check=True)
        destination = ROOT/'developer/runtime'/('katagomo-'+mode+'.exe')
        shutil.copyfile(BUILD/mode/'katago.exe',destination)
        subprocess.run([str(COMPILER/'strip.exe'),str(destination)],check=True)
    shutil.copyfile(COMPILER/'libwinpthread-1.dll',ROOT/'developer/runtime/libwinpthread-1.dll')


if __name__ == '__main__': main()
