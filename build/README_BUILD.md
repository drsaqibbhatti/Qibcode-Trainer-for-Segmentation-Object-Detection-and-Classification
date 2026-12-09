# Building the QibVision Windows installer

PyInstaller cannot cross-compile, so the `.exe` is produced on a Windows PC – the one that already runs
the training scripts is ideal (it has torch with CUDA, timm, OpenCV …).

## Steps

1. Extract `QibVision_src.zip` into the repository root so that the layout is

   ```
   <repo>\model\        <repo>\utils\        <repo>\block\        <repo>\dataloader\
   <repo>\qibvision\    <repo>\build\        <repo>\run_qibvision.bat
   ```
   (if the repository is elsewhere: `set QIBVISION_REPO=D:\path\to\repo` before step 3)

2. Optional – for a real installer install **Inno Setup 6.3 or newer**: https://jrsoftware.org/isdl.php
   (without it the script produces a portable zip instead).

3. Open the Python environment of the training scripts (Anaconda prompt / `venv\Scripts\activate`) and run

   ```
   build\build_windows.bat
   ```

   The script
   * installs PyInstaller, Pillow, PySide6, pycocotools, matplotlib,
   * copies `model/ utils/ block/ dataloader/` into `build\hvs_repo` (bundled with the app),
   * renders the icon (`build\make_icon.py`, QibCode brand mark),
   * runs PyInstaller with `build\qibvision.spec`  →  `dist\QibVision\QibVision.exe` + `QibVision-train.exe`,
   * compiles `build\installer.iss`  →  `dist\QibVision_Setup_1.0.0.exe` (+ `-1.bin`, `-2.bin` … slices; keep them
     together when copying – the setup is split because the package with torch is larger than 2 GB).

4. Run the Setup on any Windows 10/11 x64 PC. No Python needed there. Start **QibVision** from the Start menu.

## Size / variants

| build environment | package | installer |
|-------------------|---------|-----------|
| torch with CUDA   | ~5 GB   | ~2.5 GB   | GPU training & inference |
| torch CPU wheel (`pip install torch --index-url https://download.pytorch.org/whl/cpu`) | ~1 GB | ~0.5 GB | labeling, CPU inference, slow training |

## Custom icon

Put your logo as `build\logo.png` (square, 256 px or more) and run
`python build\make_icon.py --png build\logo.png` before step 3, or edit the SVG in `make_icon.py`.

## Command line use of the installed app

```
"C:\...\QibVision\QibVision-train.exe" --train-runner --config train_config.json
"C:\...\QibVision\QibVision-train.exe" --predict --model model.pth --input D:\images --overlays --csv
```

## Troubleshooting

* *ModuleNotFoundError* in the built app → add the module to `hiddenimports` in `build\qibvision.spec` and rebuild.
* Antivirus flags the fresh exe → common for PyInstaller builds; add an exception or sign the exe.
* Inno Setup error about `x64compatible` → update Inno Setup to 6.3+ (or replace with `x64` in `installer.iss`).
* Build runs out of disk space → PyInstaller needs ~3× the package size free during the build.
