@echo off

set HF_ENDPOINT=https://hf-mirror.com
set PYTHON=
set GIT=
set VENV_DIR=
set COMMANDLINE_ARGS=--cuda-malloc --skip-install --attention-sdpa --model-dtype-map model_dtype_map.json --pin-shared-memory --fp8-gemm

set FORGE_FP8_GEMM=1        REM 0 = disable (A/B test)
set FORGE_FP8_WEIGHT_SCALE=1 REM 0 = scale_b=1.0

@REM Uncomment following code to reference an existing A1111 checkout.
@REM set A1111_HOME=Your A1111 checkout dir
@REM
@REM set VENV_DIR=%A1111_HOME%/venv
@REM set COMMANDLINE_ARGS=%COMMANDLINE_ARGS% ^
@REM  --ckpt-dir %A1111_HOME%/models/Stable-diffusion ^
@REM  --hypernetwork-dir %A1111_HOME%/models/hypernetworks ^
@REM  --embeddings-dir %A1111_HOME%/embeddings ^
@REM  --lora-dir %A1111_HOME%/models/Lora

call webui.bat
