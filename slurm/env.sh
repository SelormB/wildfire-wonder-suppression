# Sourced by the job scripts: puts the 'shadow' conda environment (has JAX with CUDA) first on PATH.
ENV_DIR=""
for name in ${ENV_NAME:-shadow} wildfire; do
  for d in /projects/$USER/software/conda/envs/$name $HOME/.conda/envs/$name /projects/$USER/.conda/envs/$name; do
    [ -x "$d/bin/python" ] && { ENV_DIR=$d; break 2; }
  done
done
[ -z "$ENV_DIR" ] && { echo "ERROR: cannot find the shadow conda environment"; exit 1; }
export PATH=$ENV_DIR/bin:$PATH CONDA_PREFIX=$ENV_DIR WILDFIRE=/projects/$USER/wildfire
echo "using python: $ENV_DIR/bin/python"
