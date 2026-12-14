# Issue 15 plot comparison

Each image places the R ggplot on the left and the Python figure
on the right. The comparison checks plotted values, signs,
comparison labels and method labels.
It does not compare pixels.

`y_transform="pseudo_log"` uses Matplotlib's native `asinh` scale
(`linear_width=1`, `arcsinh(x)`). R uses `scales::transform_pseudo_log()`
(`arcsinh(x / 2)`). This is an agreed visual difference: the residual values
match, and the vertical compression of large residuals does not.

The LISA map is not in this side-by-side run because the R `sf` package is
not installed in the comparison environment. The Python map is covered by
`tests/test_plot_validation_lisa.py`.

## metrics

Behaviour is checked in pytest; this image is the visual pair. Status: saved.

![metrics](issue-15-plot-r-parity/metrics-side-by-side.png)

## residuals-pseudo-log

Pseudo-log values match; the axis transform differs, as agreed. Status: values match.

![residuals-pseudo-log](issue-15-plot-r-parity/residuals-pseudo-log-side-by-side.png)

## residuals-identity

Identity scales use the same residual values. Status: values match.

![residuals-identity](issue-15-plot-r-parity/residuals-identity-side-by-side.png)

## scatter

Behaviour is checked in pytest; this image is the visual pair. Status: saved.

![scatter](issue-15-plot-r-parity/scatter-side-by-side.png)

## bands

Behaviour is checked in pytest; this image is the visual pair. Status: saved.

![bands](issue-15-plot-r-parity/bands-side-by-side.png)

## distribution

Behaviour is checked in pytest; this image is the visual pair. Status: saved.

![distribution](issue-15-plot-r-parity/distribution-side-by-side.png)

## pairwise

Behaviour is checked in pytest; this image is the visual pair. Status: saved.

![pairwise](issue-15-plot-r-parity/pairwise-side-by-side.png)

## structure

Behaviour is checked in pytest; this image is the visual pair. Status: saved.

![structure](issue-15-plot-r-parity/structure-side-by-side.png)
