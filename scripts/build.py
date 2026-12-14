"""Compile the dependency-free Rust core and refresh the browser module."""
from pathlib import Path
import subprocess
import shutil

root = Path(__file__).resolve().parents[1]
subprocess.run(['cargo','build','--release','--locked','--target','wasm32-unknown-unknown',
                '--target-dir',str(root/'target'),'-j','2'],cwd=root,check=True)
shutil.copyfile(root/'target/wasm32-unknown-unknown/release/mnist_weight_lab.wasm',root/'web/lab.wasm')
