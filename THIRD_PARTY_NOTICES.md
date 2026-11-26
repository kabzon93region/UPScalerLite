# Third-party notices

UpscaleLite is distributed under the GNU General Public License v3.0
(see [LICENSE](LICENSE)). It contains code derived from the projects below.
Original project code (`upscale_webui.py`, `upscale_webui.html`,
`tray_manager.py`, `convert_models.py`, `modules/config.py`) is
Copyright (c) 2026 UpscaleLite contributors and is licensed under GPL-3.0.

## Components

| Path in this repository | Origin | License |
|---|---|---|
| `ldm_patched/modules/utils.py`, `ldm_patched/modules/checkpoint_pickle.py` | [ComfyUI](https://github.com/comfyanonymous/ComfyUI) — modified for this project | GPL-3.0 |
| `ldm_patched/pfn/` (package layout and architecture wrappers) | [Fooocus](https://github.com/lllyasviel/Fooocus) | GPL-3.0 |
| `ldm_patched/pfn/architecture/SRVGG.py` | BasicSR / [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), via Fooocus | Apache-2.0 / BSD-3-Clause |
| `ldm_patched/pfn/architecture/RRDB.py`, `ldm_patched/pfn/architecture/block.py` | [BasicSR](https://github.com/XPixelGroup/BasicSR) — adapted via [VSGAN](https://github.com/rlaphoenix/VSGAN) and Fooocus | Apache-2.0 (BasicSR), MIT (VSGAN) |
| `ldm_patched/pfn/architecture/SwinIR.py` | [SwinIR](https://github.com/JingyunLiang/SwinIR) by Ze Liu and Jingyun Liang | Apache-2.0 |
| `ldm_patched/pfn/architecture/timm/` | [timm](https://github.com/huggingface/pytorch-image-models) by Ross Wightman | Apache-2.0 |
| `modules/extra_utils.py` | [Fooocus](https://github.com/lllyasviel/Fooocus) — verbatim copy | GPL-3.0 |

The full Apache License 2.0 text is provided in
[LICENSE-APACHE-2.0.txt](LICENSE-APACHE-2.0.txt), and the BSD 3-Clause text
for the Real-ESRGAN portions in
[LICENSE-REALESRGAN-BSD-3.txt](LICENSE-REALESRGAN-BSD-3.txt).
The GPL-3.0 text is provided in [LICENSE](LICENSE).
Full text of the MIT license for the VSGAN portions is reproduced below.

## Model weights

Model weights are not included in this repository. `realesr-general-x4v3`
is part of [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) and is
distributed under the BSD 3-Clause license by its authors.

## MIT license (VSGAN portions)

```text
MIT License

Copyright (c) 2019-2021 PHOENiX

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
