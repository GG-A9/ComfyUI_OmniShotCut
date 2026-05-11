# ComfyUI_OmniShotCut

[ComfyUI_OmniShotCut](https://github.com/GG-A9/ComfyUI_OmniShotCut): Video slicing tool based on OmniShotCut

---

1.Installation  
-----
Need to install [ffmpeg](https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-full.7z) first.

  In the ./ComfyUI/custom_nodes directory, run the following:   
```
git clone https://github.com/GG-A9/ComfyUI_OmniShotCut
```
2.requirements  
----
```
pip install -r requirements.txt
```
3.checkpoints
----
```
cd ../../ComfyUI_OmniShotCut/checkpoints
git clone https://huggingface.co/uva-cv-lab/OmniShotCut/resolve/main/OmniShotCut_ckpt.pth
```
```
ComfyUI/custom_nodes/ComfyUI_OmniShotCut
├── checkpoints/
│   └── OmniShotCut_ckpt.pth
```
4.Example
----
![Workflow Preview](https://github.com/GG-A9/ComfyUI_OmniShotCut/raw/main/workflow/Snipaste_.png)
----
5.Credits🤗🤗🤗
---
* Special thanks to the creators of [OmniShotCut](https://github.com/UVA-Computer-Vision-Lab/OmniShotCut) for their foundational work.
* This project is inspired by / built upon [OmniShotCut].
