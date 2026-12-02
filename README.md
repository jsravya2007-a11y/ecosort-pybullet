# EcoSort — AI waste-segregation demo

EcoSort simulates a conveyor-belt sorting cell that reads noisy sensor data, classifies waste with weighted k-nearest neighbours, and sends items to recycling bins.

## Run it in your browser

**[Open the live browser demo](https://jsravya2007-a11y.github.io/ecosort-pybullet/)**

The demo starts automatically and also lets you choose the item count, bin capacity, and random seed. It runs as a static page; no Python install is needed.

The browser version reproduces the sensor/classification and reporting flow with an illustrative animation. It does not run PyBullet's URDF robot physics. For the full desktop simulation, see below.

## Run the full PyBullet simulation locally

```powershell
python -m pip install pybullet numpy
python project.py
```

For a faster, non-graphical run:

```powershell
python project.py --headless --items 16 --capacity 4 --seed 7
```

The desktop simulation requires a local display for its 3D PyBullet scene. It writes the processed-item report to `ecosort_log.csv`.
