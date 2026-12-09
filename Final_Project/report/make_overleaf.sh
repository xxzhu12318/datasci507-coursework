#!/bin/sh
# Build report/overleaf.zip: main.tex + the figures it uses, flat layout for Overleaf upload.
cd "$(dirname "$0")"
rm -rf overleaf overleaf.zip && mkdir -p overleaf/figures
sed 's#\\graphicspath{{../figures/}}#\\graphicspath{{figures/}}#' main.tex > overleaf/main.tex
for f in $(grep -o 'includegraphics\[[^]]*\]{[^}]*}' main.tex | sed 's/.*{\(.*\)}/\1/'); do
  [ -f "../figures/$f" ] && cp "../figures/$f" overleaf/figures/ || { echo "missing figure: $f (placeholder used)"; conda run -n ds507fp python -c "import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt;f=plt.figure(figsize=(6,2.8));f.text(.5,.5,'figure pending: $f',ha='center');f.savefig('overleaf/figures/$f',dpi=100)"; }
done
(cd overleaf && zip -qr ../overleaf.zip .)
echo "wrote $(pwd)/overleaf.zip"; unzip -l overleaf.zip
