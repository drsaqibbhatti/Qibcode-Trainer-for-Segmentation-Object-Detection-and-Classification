"""PyInstaller entry script for QibVision (GUI exe and console training exe share it)."""
import multiprocessing
import os
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (here, os.path.dirname(here)):
        if os.path.isdir(os.path.join(cand, "qibvision")) and cand not in sys.path:
            sys.path.insert(0, cand)
    from qibvision.app import main

    sys.exit(main())
