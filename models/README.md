# Model files

`label_map_include.json` maps the 263 INCLUDE class names to output indices.

The ONNX binary `include.onnx` is generated locally by running:

```bat
py -3.11 tools\export_include_onnx.py
```

or double-clicking `tools\build_model_windows.bat` from the project root. It is intentionally not included in this source ZIP. After a successful export, upload `include.onnx` into this folder in the GitHub repository so Vercel serves it at `/models/include.onnx`.
