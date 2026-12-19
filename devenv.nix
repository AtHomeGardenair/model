{
  pkgs,
  lib,
  config,
  inputs,
  ...
}: {
  # https://devenv.sh/basics/
  env.GREET = "devenv";

  # https://devenv.sh/packages/

  languages.python = {
    enable = true;
    package = pkgs.python313;
    venv.enable = true;
    uv = {
      enable = true;
      sync.enable = true;
    };
  };

  # https://devenv.sh/processes/
  # processes.dev.exec = "${lib.getExe pkgs.watchexec} -n -- ls -la";

  # https://devenv.sh/services/
  # services.postgres.enable = true;

  # https://devenv.sh/scripts/
  scripts.hello.exec = ''
    echo hello from $GREET
  '';

  scripts.gpu-check.exec = ''
    python -c "import tensorflow as tf; print('TensorFlow', tf.__version__); print('GPUs:', tf.config.list_physical_devices('GPU'))"
  '';

  # https://devenv.sh/basics/
  enterShell = ''
    hello         # Run scripts directly
    git --version # Use packages

    # The tensorflow[and-cuda] wheels install CUDA/cuDNN .so files here.
    # Add these paths unconditionally: non-existent directories in
    # LD_LIBRARY_PATH are ignored by the loader, but a path that is only
    # added once the directory exists is too late for an already-running
    # shell (e.g. the first shell entry, before `uv sync` has installed
    # the wheels).
    venv="$VIRTUAL_ENV"
    if [ -z "$venv" ]; then venv="$DEVENV_ROOT/.devenv/state/venv"; fi
    for pyverdir in "$venv"/lib/python*; do
      for pkg in cublas cuda_cupti cuda_nvcc cuda_nvrtc cuda_runtime cudnn cufft curand cusolver cusparse nccl nvjitlink; do
        export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$pyverdir/site-packages/nvidia/$pkg/lib"
      done
    done
    if [ -d /run/opengl-driver/lib ]; then
      export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:/run/opengl-driver/lib"
    fi

    export TF_FORCE_GPU_ALLOW_GROWTH=true
  '';

  # https://devenv.sh/tasks/
  # tasks = {
  #   "myproj:setup".exec = "mytool build";
  #   "devenv:enterShell".after = [ "myproj:setup" ];
  # };

  # https://devenv.sh/tests/
  enterTest = ''
    echo "Running tests"
    git --version | grep --color=auto "${pkgs.git.version}"
  '';

  # https://devenv.sh/git-hooks/
  # git-hooks.hooks.shellcheck.enable = true;

  # See full reference at https://devenv.sh/reference/options/
}
