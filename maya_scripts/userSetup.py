"""Automatically installs the Moldavite menu, shelf, and renderer on Maya startup."""

import os

from maya import utils

# Before hdCycles compiles anything in this Maya: no Metal binary archives (each new one leaves a
# gpuarchiver-* folder in the user's cache for good; cycles_render.METAL_ENV_DEFAULTS says why).
# Only when unset: CYCLES_METAL_DISABLE_BINARY_ARCHIVES=0 keeps Cycles' archives.
os.environ.setdefault("CYCLES_METAL_DISABLE_BINARY_ARCHIVES", "1")


def _check_mayahydra():
    # Before anything loads MayaHydra: is Moldavite's MayaHydra (Moldavite.mod's MAYAHYDRA section) still
    # built for this Maya's MayaUSD? If not, the section goes and the user is asked to restart.
    try:
        import silica_mayahydra
        silica_mayahydra.startup_check()
    except Exception as exc:
        print(f"[Moldavite] MayaHydra check skipped: {exc}")


_check_mayahydra()


def _init_silica():
    try:
        import silica_maya
        silica_maya.install_menu()
    except Exception as exc:
        print(f"[Moldavite] Menu initialization skipped: {exc}")


utils.executeDeferred(_init_silica)
