# -*- coding: utf-8 -*-
"""
PyInstaller spec: LLM Gateway (onedir mode)
Excludes heavy unused ML/AI frameworks dragged in by litellm.
"""
from PyInstaller.utils.hooks import collect_submodules, collect_data_files
import os, sys

APP_DIR = r'D:\0.litellm\llm_gateway'
CONDA_BIN = r'C:\Users\chenl\.conda\envs\litellm\Library\bin'

# Collect only litellm submodules we actually need (proxy/router/callbacks)
# Do NOT collect_submodules for everything - that pulls in torch/TF/keras
litellm_hiddenimports = collect_submodules('litellm')
httpx_hiddenimports = collect_submodules('httpx')
fastapi_hiddenimports = collect_submodules('fastapi')

# Extra binaries PyInstaller misses (ctypes needs ffi-8.dll)
extra_binaries = []
for dll in ['ffi-8.dll']:
    src = os.path.join(CONDA_BIN, dll)
    if os.path.exists(src):
        extra_binaries.append((src, '.'))
    else:
        print(f'[WARN] Missing DLL: {src}')

# Filter out heavy unused submodules from litellm
EXCLUDE_SUBMODULES = [
    'torch', 'tensorflow', 'keras', 'sklearn', 'scipy',
    'librosa', 'grpc', 'sounddevice', 'opencv', 'cv2',
    # NOTE: tokenizers is NOT excluded - litellm/utils.py hard-imports it
    'matplotlib', 'seaborn', 'plotly', 'bokeh',
    'torchvision', 'torchaudio',
    'transformers', 'datasets', 'evaluate',
    # NOTE: tokenizers NOT excluded - litellm/utils.py hard-imports it
    'xgboost', 'lightgbm', 'catboost',
    'paddle', 'paddlepaddle',
    'onnx', 'onnxruntime',
    'keras_cv', 'keras_nlp', 'keras_hub',
    'flax', 'jax',
    'pytorch_lightning', 'lightning',
    'huggingface',
    'numba', 'numexpr', 'bottleneck',
    'spacy', 'nltk',
    'dask',
    'ray',
    'mlflow', 'wandb', 'comet_ml',
    'openvino',
    'cupy', 'cupy_cuda',
    'tensorboard',
    'google.cloud', 'google.apitools',
    'apache.tvm',
    'paddlets',
]

def _filter_submodules(modules):
    """Remove heavy unused submodules from hiddenimports list"""
    excluded = set()
    for pat in EXCLUDE_SUBMODULES:
        excluded.add(pat)
        # Also exclude submodules starting with this prefix
    result = []
    for m in modules:
        if any(m == pat or m.startswith(pat + '.') for pat in EXCLUDE_SUBMODULES):
            continue
        result.append(m)
    return result

litellm_hiddenimports = _filter_submodules(litellm_hiddenimports)

datas = []
datas.append((os.path.join(APP_DIR, 'templates'), 'templates'))
datas.append((os.path.join(APP_DIR, 'static'), 'static'))
try:
    datas += collect_data_files('litellm')
except Exception as e:
    print(f"[WARN] collect_data_files('litellm'): {e}")

a = Analysis(
    [os.path.join(APP_DIR, 'start.py')],
    pathex=[APP_DIR],
    binaries=extra_binaries,
    datas=datas,
    hiddenimports=litellm_hiddenimports + httpx_hiddenimports + fastapi_hiddenimports + [
        # Local modules (not auto-detected by string imports in uvicorn.run)
        'proxy', 'db', 'auto_tune', 'import_config',
        # Core deps
        'jinja2', 'uvicorn', 'pydantic', 'sqlite3', 'secrets',
        'numpydoc', 'tokenizers', 'dotenv',
    ],
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        'tkinter', 'unittest', 'pydoc', 'pytest', 'docutils',
        # Heavy ML/AI frameworks - not needed for proxy
        'torch', 'torchvision', 'torchaudio',
        'tensorflow', 'tensorflow_io',
        'keras', 'keras_cv', 'keras_nlp', 'keras_hub',
        'sklearn',
        'scipy',
        'librosa',
        'grpc', 'grpcio',
        'sounddevice',
        'opencv', 'cv2', 'cv2_python',
        'matplotlib', 'seaborn', 'plotly', 'bokeh',
        'transformers', 'datasets', 'evaluate',
        'xgboost', 'lightgbm', 'catboost',
        'paddle', 'paddlepaddle',
        'onnx', 'onnxruntime',
        'flax', 'jax',
        'pytorch_lightning', 'lightning',
        'huggingface',
        'numba', 'numexpr', 'bottleneck',
        'spacy', 'nltk',
        'dask',
        'ray',
        'mlflow', 'wandb', 'comet_ml',
        'openvino',
        'cupy', 'cupy_cuda',
        'tensorboard',
        'google.cloud', 'google.apitools',
        'apache.tvm',
        'paddlets',
        # Also exclude tests only (integrations has hard deps from caching)
        'litellm.tests',
        # NOTE: tokenizers NOT excluded - litellm/utils.py hard-imports it
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='llm-gateway',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    name='llm-gateway',
)
