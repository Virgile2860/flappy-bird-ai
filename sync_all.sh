#!/bin/zsh
set -e
PROJ_DIR="$HOME/Desktop/Autres/Projets_IA/Flappy_Bird"
SITE_DIR="/Users/virgile/.gemini/antigravity/scratch/virgilebausset-portfolio"
DRIVE_GA_NB_ID="1f4BrsYaz8rLNGqrBhmH3rSN3EX68gEbI"

echo "1/3 -> Syncing web files to portfolio site..."
F1_DIR="$HOME/Desktop/Autres/Projets_IA/Voiture_F1/data"
cp "$F1_DIR/track.json" "$PROJ_DIR/play/f1_track.json" 2>/dev/null || true
cp "$F1_DIR/champion_brain.json" "$PROJ_DIR/play/f1_champion_brain.json" 2>/dev/null || true
cp "$PROJ_DIR/play/index.html" "$PROJ_DIR/play/studio.html" "$PROJ_DIR/play/f1.html" "$PROJ_DIR/play/f1_track.json" "$PROJ_DIR/play/f1_champion_brain.json" "$PROJ_DIR/play/f1_real_gps.json" "$SITE_DIR/flappy-bird-ai/"
cp "$PROJ_DIR/exports/ga_best_brain.json" "$PROJ_DIR/exports/ga_metrics.json" "$SITE_DIR/flappy-bird-ai/" 2>/dev/null || true
cp "$PROJ_DIR/exports/dqn_best_brain.json" "$PROJ_DIR/exports/dqn_metrics.json" "$SITE_DIR/flappy-bird-ai/" 2>/dev/null || true
cp "$PROJ_DIR/exports/dqn_15k_best_brain.json" "$SITE_DIR/flappy-bird-ai/" 2>/dev/null || true
cp "$PROJ_DIR/exports/ga_best_brain.json" "$PROJ_DIR/exports/dqn_best_brain.json" "$PROJ_DIR/exports/dqn_15k_best_brain.json" "$PROJ_DIR/play/" 2>/dev/null || true
cp "$PROJ_DIR/exports/llm_challenge/claude_brain.json" "$PROJ_DIR/exports/llm_challenge/gemini_brain.json" "$PROJ_DIR/exports/llm_challenge/chatgpt_brain.json" "$SITE_DIR/flappy-bird-ai/" 2>/dev/null || true
cp "$PROJ_DIR/exports/llm_challenge/claude_brain.json" "$PROJ_DIR/exports/llm_challenge/gemini_brain.json" "$PROJ_DIR/exports/llm_challenge/chatgpt_brain.json" "$PROJ_DIR/play/" 2>/dev/null || true

echo "2/3 -> Pushing both repositories to GitHub..."
git -C "$PROJ_DIR" add -A
git -C "$PROJ_DIR" diff --cached --quiet || git -C "$PROJ_DIR" commit -m "${1:-Sync project updates}"
git -C "$PROJ_DIR" push origin main

git -C "$SITE_DIR" add flappy-bird-ai/
git -C "$SITE_DIR" diff --cached --quiet || git -C "$SITE_DIR" commit -m "${1:-Sync Flappy Bird AI web assets}"
git -C "$SITE_DIR" push origin main

echo "3/3 -> Syncing GA notebook to Google Drive (if gdrive CLI available)..."
if command -v gdrive >/dev/null 2>&1; then
  gdrive mutate update "$DRIVE_GA_NB_ID" "$PROJ_DIR/01_flappy_bird_genetic_algorithm.ipynb" --mime-type application/vnd.google.colaboratory || true
fi
echo "All synced: Desktop <-> GitHub <-> Site <-> Google Drive!"
