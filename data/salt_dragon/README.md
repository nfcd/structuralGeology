# SaltDragon model set-ups (Pichel et al., 2018)

Initial conditions for the four numerical models of Pichel et al. (2018),
*Geometry and kinematics of salt-detached ramp-syncline basins*,
J. Struct. Geol. 115, 208–230, used by `functions/saltdragon.py` and
`notebooks/nb48_ramp_syncline_basins.ipynb`.

Each model is fully defined by its (fixed) base-salt relief plus a few scalar
parameters. All models are non-dimensional: 45 cells, 20 translation steps of
one cell, pre-kinematic thickness 3.0, initially flat top of salt.

| model | base-salt relief | top-salt | aggradation |
|-------|------------------|----------|-------------|
| 1 | single basinward ramp     | 22.0 | 0.10 |
| 2 | two basinward ramps       | 21.0 | 0.05 |
| 3 | single landward ramp      | 20.4 | 0.20 |
| 4 | horst (landward+basinward)| 21.0 | 0.15 |

## `model{1-4}.json`

```
{
  "meta": { model, npx, top_salt, prekin_thickness, aggradation,
            translation, n_steps },
  "base_salt": [ elevation per cell ]     # fixed, rigid pre-salt relief
}
```

The values were read from the supplementary PowerPoint animations of the paper
(each slide is a stacked-area chart of one time step); only the initial stage is
kept here, since `saltdragon` reproduces the full evolution.
