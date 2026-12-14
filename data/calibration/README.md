# Joint calibration curves

Place digitized moment-rotation curves here as two-column CSV files with a
header row:

```
rotation_rad,moment_kNm
0.000,0.00
0.005,0.61
...
```

Fit Equation (2) to a curve with

```
python scripts/calibrate_joint.py data/calibration/<curve>.csv --plot fit.png
```

and copy the fitted `k0`, `Mu` and `n` into the `joints` block of the
configuration file.
