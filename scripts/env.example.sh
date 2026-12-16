# scripts/env.example.sh
# Copy to scripts/env.sh and edit the paths for your machine (env.sh is git-ignored).
export MVTEC_ROOT=data/mvtec              # MVTec AD
export VISA_ROOT=data/visa                # VisA (with split_csv/1cls.csv)
export MPDD_ROOT=data/mpdd                # MPDD
export MVTEC_AD2_ROOT=data/mvtec_ad_2     # MVTec AD 2
export RIGEL_CACHE=cache                  # token / research caches
export RIGEL_RESULTS=results/rigel_cad    # outputs of the thesis scripts
export DEVICE=cuda
export PYTHON=python
