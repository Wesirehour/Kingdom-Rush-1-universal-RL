# Kingdom Rush 1 — Universal AI (Spatial-Graph MaskablePPO)

A map-agnostic Reinforcement Learning agent designed to **perfectly clear all 26 stages × 3 modes (Campaign / Heroic / Iron) at Veteran difficulty** in *Kingdom Rush* (LÖVE 0.10.2 + LuaJIT 2.0.4).

## Portable Standalone Headless Runtime (No Steam Required!)

This private repository includes a self-contained **~16.5 MB** Windows headless runtime (`headless_runtime/`, zero `steam_api.dll`, zero 359 MB `.exe`, zero 382 MB textures/audio). You can clone this repo onto **any Windows PC without Steam** and train immediately.

> **Note:** Keep this repository **Private** because `headless_runtime/` contains original *Kingdom Rush* Lua logic/level scripts. Graphical live-watch mode (`scripts/watch_ai.py`) requires the full local `game_runtime/` assets.

## Setup on a New Windows PC (No Steam Needed)

```powershell
# 1. Clone your private repo
git clone <your-private-repo-url>
cd KingDom_Rush

# 2. Create Python 3.11 virtual environment
python -m venv .venv

# 3. Install PyTorch CUDA (match your GPU/CUDA driver, e.g. cu124) + dependencies
.\.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\pip.exe install -r requirements.txt

# 4. Verify standalone headless runtime & benchmark multi-worker throughput
.\.venv\Scripts\python.exe scripts\bench_env.py
```

## Training & Evaluation Commands

```powershell
# Fast MVP validation (Stages 1-4 Campaign Veteran)
.\.venv\Scripts\python.exe scripts\train.py --preset mvp --num-envs 8 --total-steps 300000 --save-dir checkpoints/mvp_300k

# Full 3-Phase Progressive Curriculum (all 78 stages: Campaign + Heroic + Iron Veteran)
.\.venv\Scripts\python.exe scripts\train.py --preset curriculum --num-envs 8 --total-steps 3000000 --save-dir checkpoints/full_vet

# Resume from a checkpoint
.\.venv\Scripts\python.exe scripts\train.py --preset all --num-envs 8 --total-steps 2000000 --resume checkpoints/full_vet/phase3/latest.pt --save-dir checkpoints/full_vet_cont

# Monitor training curves in TensorBoard
.\.venv\Scripts\tensorboard.exe --logdir checkpoints

# Evaluate across all 78 Veteran stages and save JSON scorecard
.\.venv\Scripts\python.exe scripts\evaluate.py --checkpoint checkpoints/full_vet/phase3/best.pt --levels 1-26 --modes 1,2,3 --difficulty 3

# Watch trained AI play live in the real graphical window (requires local game_runtime/)
.\.venv\Scripts\python.exe scripts\watch_ai.py --checkpoint checkpoints/full_vet/phase3/best.pt --speed 2
```
