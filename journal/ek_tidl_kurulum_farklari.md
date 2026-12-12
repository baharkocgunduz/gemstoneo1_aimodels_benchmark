# Ek · TI edgeai-tidl-tools kurulumundan farklar (ham notlar)

Bu dosya, kurulum sırasında tutulan teknik notların olduğu gibi aktarılmış hali (İngilizce). Türkçe anlatım için journal/02'ye bakın.

```
Deviations from TI's stock edgeai-tidl-tools 11_00_06_00 Docker build (2026-12-09)
TOOLS = ~/edgeai-tidl-tools (already at tag 11_00_06_00, clean; TI files NOT modified)

1. No sudo: built with plain `docker build` (user is in the docker group).
   setup_docker.sh skipped (it only installs docker / adds the group; Docker 29.9.3 already installed).
2. REPO_LOCATION and PROXY left empty / "none" (TI-internal options).
3. Dockerfile: built from a copy, ~/tidl_setup_logs/Dockerfile.pip_retry, not scripts/docker/Dockerfile.
   Only difference: one line inserted before `COPY requirements_pc.txt`:
     ENV PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10 PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu
   Why:
   - Tries 1 and 2 (stock Dockerfile) failed while pip downloaded torch from PyPI:
     ReadTimeoutError: HTTPSConnectionPool(host='files.pythonhosted.org', port=443): Read timed out.
     -> longer pip timeout and retries.
   - PyPI torch pulls several GB of CUDA (nvidia-*) wheels; we only use the CPU TIDL tools,
     so the CPU-only torch index is added (torch 2.14.1+cpu preferred over 2.14.1).
   Build command (run from TOOLS):
     docker build --build-arg REPO_LOCATION= --build-arg PROXY=none \
       -f ~/tidl_setup_logs/Dockerfile.pip_retry -t edgeai_tidl_tools_x86_ubuntu_22 .
4. Try 3 (timeout/retry ENV only, CUDA torch) was stopped early in favour of try 4 (CPU torch).
5. Try 4 (CPU torch) was stopped on request at 2026-12-09 ~16:06 (unstable internet), before pip
   reached torch. apt layers stayed in the docker build cache. COCO paused with a partial val2017.zip.
6. Try 5 (same Dockerfile copy, CPU torch) succeeded on 2026-12-11 in 1576 s (~26 min).
   Log confirms torch-2.14.1+cpu (196 MB) from download.pytorch.org/whl/cpu; zero nvidia-* packages.
   Image edgeai_tidl_tools_x86_ubuntu_22 (ID fd8fda86f804), 5.82 GB.
7. Persistent container instead of TI's run_docker.sh (one-shot container):
   setup.sh pip-installs onnxruntime_tidl / tflite_runtime / tvm / dlr into the container's own
   filesystem, so those installs would be lost when a --rm container exits (tidl_tools and
   the OSRT libraries go into the bind-mounted TOOLS dir and persist either way).
   So a named container is created once and reused:
     docker run -d --name tidl -w /home/root --shm-size=4096m \
       --mount source=$HOME/edgeai-tidl-tools,target=/home/root,type=bind \
       edgeai_tidl_tools_x86_ubuntu_22 sleep infinity
     docker exec -w /home/root tidl bash -lc 'export SOC=am67a && source ./setup.sh'
   After a reboot: `docker start tidl`.
8. setup.sh (SOC=am67a) in the tidl container: exit 0 in 1346 s (~22 min), log setup_sh.log.
   One sub-step failed inside it: pip build of onnx-graphsurgeon
     (git+https://github.com/NVIDIA/TensorRT@release/8.5#subdirectory=tools/onnx-graphsurgeon)
     -> "ModuleNotFoundError: No module named 'numpy'" in pip's isolated build env.
   Fixed afterwards by installing the same revision without build isolation:
     docker exec tidl pip3 install --no-input --no-build-isolation \
       "git+https://github.com/NVIDIA/TensorRT@release/8.5#subdirectory=tools/onnx-graphsurgeon"
   -> onnx_graphsurgeon 0.3.26.
9. Verification: TIDL_TOOLS_PATH=/home/root/tools/AM67A/tidl_tools;
   onnxruntime 1.15.0 providers [TIDLExecutionProvider, TIDLCompilationProvider, CPUExecutionProvider];
   tflite_runtime ok; torch 2.14.1+cpu.
10. COCO val2017: 5000 images + annotations (download 1103 s). make_subsets.py (seed 42):
    4952 annotated images; benchmark 1000 images / 7433 annotations; calibration 100;
    sha256 benchmark_1000.txt e45981daf9a331d790108c6b3fe3d126bfae4d13ef3329aca680cca680f0dab3
    sha256 calib_100.txt      7318f09a9a0934029473cbead64171ca23e90b7b27f9eeb483231c4dffd58d2d
11. Do NOT `source ./setup.sh` before every job: it re-runs the whole installation (re-downloads
    and pip-reinstalls TI's wheels). Pass the environment it prints directly instead
    (scripts/pc/tidl_exec.sh does this). One accidental re-run happened on 2026-12-11 ~18:25; it was
    left to finish so the TI onnxruntime install would not be left half-replaced.
12. Model export ran in throwaway containers (docker run --rm) so TI's pinned packages in `tidl`
    stay untouched; CPU torch via PIP_EXTRA_INDEX_URL. YOLOX export script needed 3 fixes:
    no editable install (PYTHONPATH instead), torch.onnx._export shim ->
    torch.onnx.export(dynamo=False), onnxruntime added for onnxsim; plus an output-file check.
13. ONNX made TIDL-friendly with scripts/export/tidl_onnx_fix.py (onnxsim folds Shape; stride-1
    kxk MaxPool -> chain of 3x3; shape inference). Outputs identical to the originals (max abs diff
    0.0 on a COCO image). compile_models.py: shape inference before ONNX compile (as TI's examples
    do) + error if no .bin is produced.
    Node split after the fix: yolov8n/s 235 C7x / 2 CPU (3 subgraphs), yolox_s 280 / 4 (1),
    ssd_mobilenetv2 104 / 0 (1).
14. Compile paused 2026-12-11 ~19:03 on request (all 4 had been running in parallel, none finished).
15. 2026-12-12 ~13:33: laptop had rebooted (tidl container Exited 137). `docker start tidl`;
    TI runtime still present. All four compiles restarted in parallel, same settings
    (100 frames x 5 iterations).
```
