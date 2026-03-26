# -*- mode: python ; coding: utf-8 -*-
# Build with:  pyinstaller yolo_dashboard.spec
# Output exe:  dist/yolo_dashboard/yolo_dashboard.exe

a = Analysis(
    ['web_dashboard.py'],
    pathex=['.'],
    binaries=[],
    datas=[],
    hiddenimports=[
        'cv2',
        'numpy',
        'onnxruntime',
        'flask',
        'werkzeug',
        'werkzeug.serving',
        'werkzeug.routing',
        'werkzeug.exceptions',
        'jinja2',
        'click',
        'itsdangerous',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='yolo_dashboard',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
