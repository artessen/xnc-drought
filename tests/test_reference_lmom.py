"""Cross-check against J. R. M. Hosking's R package lmom, the reference L-moments implementation.

Skipped when Rscript or lmom is not installed. SPI uses the gamma distribution with a probability
of zero, SPEI the generalised logistic (log-logistic) distribution, both fitted by L-moments per
calendar month over 1981-2010 on k-month running sums.
"""
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

import xnc_drought as xd

from conftest import synth

R_SCRIPT = r"""
suppressMessages(library(lmom))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1]); k <- as.integer(args[2]); dist <- args[3]; minv <- as.numeric(args[4])
out <- list()
for (p in unique(d$pixel)) {
  s <- d[d$pixel == p, ]; s <- s[order(s$year, s$month), ]
  acc <- as.numeric(stats::filter(s$value, rep(1, k), sides = 1))
  z <- rep(NA_real_, nrow(s))
  for (m in 1:12) {
    idx <- which(s$month == m); ref <- idx[s$year[idx] >= 1981 & s$year[idx] <= 2010]
    xr <- acc[ref]; xr <- xr[!is.na(xr)]
    if (dist == "gam") {
      p0 <- mean(xr <= minv); par <- pelgam(samlmu(xr[xr > minv]))
      F <- function(x) p0 + (1 - p0) * cdfgam(x, par)
    } else {
      par <- pelglo(samlmu(xr)); F <- function(x) cdfglo(x, par)
    }
    z[idx] <- qnorm(F(acc[idx]))
  }
  out[[length(out) + 1]] <- data.frame(pixel = p, year = s$year, month = s$month, z = z)
}
write.csv(do.call(rbind, out), args[5], row.names = FALSE)
"""


def _have_r_lmom():
    if shutil.which("Rscript") is None:
        return False
    r = subprocess.run(["Rscript", "-e", "quit(status = !requireNamespace('lmom', quietly = TRUE))"])
    return r.returncode == 0


pytestmark = pytest.mark.skipif(not _have_r_lmom(), reason="Rscript with the lmom package is not available")


def _long(da, name):
    df = da.to_dataframe(name=name).reset_index()
    df["pixel"] = df.groupby(["lat", "lon"]).ngroup()
    df["year"] = df.time.dt.year
    df["month"] = df.time.dt.month
    return df


@pytest.mark.parametrize("index, dist, minv, k", [
    ("spi", "gam", 0.01, 1), ("spi", "gam", 0.01, 3), ("spi", "gam", 0.01, 12),
    ("spei", "glo", -9999, 1), ("spei", "glo", -9999, 6),
])
def test_matches_hosking_lmom(tmp_path, index, dist, minv, k):
    da = synth(zeros=0.05, seed=11) if index == "spi" else synth(zeros=0.0, shift=-60.0, seed=12)
    script = tmp_path / "ref.R"
    script.write_text(R_SCRIPT)
    inp = _long(da, "value")[["pixel", "year", "month", "value"]]
    inp.to_csv(tmp_path / "in.csv", index=False)
    subprocess.run(["Rscript", str(script), str(tmp_path / "in.csv"), str(k), dist, str(minv), str(tmp_path / "out.csv")], check=True)
    ref = pd.read_csv(tmp_path / "out.csv")
    z = getattr(xd, index)(var=da, var_name="v", periodicity="monthly", agg_period=[k], reference_period=[1981, 2010], ncores=1)[0][index]
    m = ref.merge(_long(z, "py")[["pixel", "year", "month", "py"]], on=["pixel", "year", "month"])
    both = np.isfinite(m.z) & np.isfinite(m.py)
    assert (np.isfinite(m.z) == np.isfinite(m.py)).all()
    assert both.sum() > 0.9 * len(m)
    d = np.abs(m.z[both] - m.py[both])
    core = both & (m.z.abs() < 3.5)
    assert np.abs(m.z[core] - m.py[core]).max() < 1e-4      # float32 parameters limit the far tail only
    assert d.max() < 1e-2
