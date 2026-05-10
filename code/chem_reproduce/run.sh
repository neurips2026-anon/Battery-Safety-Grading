#!/bin/bash
# ================================================================
# Cross-chemistry pipeline reproduction (paper SVI-B) - one-click runner.
# Run on any Linux host with internet:
#   chmod +x run.sh && ./run.sh
# ================================================================
set -e

WORK_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="$WORK_DIR/data"
OUT_DIR="$WORK_DIR/output"

echo "============================================"
echo "Cross-chemistry pipeline - 7 cells / 3 datasets"
echo "============================================"
echo "Working directory: $WORK_DIR"
echo ""

# -- 1. Install dependencies --
echo "[1/4] Installing Python dependencies..."
pip install numpy pandas scipy scikit-learn openpyxl -q 2>/dev/null || \
pip install numpy pandas scipy scikit-learn openpyxl --break-system-packages -q 2>/dev/null
echo "  done."

# -- 2. Download datasets --
echo ""
echo "[2/4] Cloning datasets from upstream GitHub..."
mkdir -p "$DATA_DIR"

# 2a. CALCE CS2 (LCO)
if [ ! -d "$DATA_DIR/CALCE" ]; then
    echo "  Cloning CALCE CS2 (LCO, ~170MB)..."
    git clone --depth 1 https://github.com/XiuzeZhou/CALCE.git "$DATA_DIR/CALCE" 2>/dev/null
    echo "  CALCE done."
else
    echo "  CALCE already present, skipping."
fi

# 2b. BEEP (contains SNL LFP and Severson/MATR LFP)
if [ ! -d "$DATA_DIR/beep" ]; then
    echo "  Cloning TRI-AMDD/BEEP (SNL LFP + Severson LFP, ~1.3GB)..."
    git clone --depth 1 https://github.com/TRI-AMDD/beep.git "$DATA_DIR/beep" 2>/dev/null
    echo "  BEEP done."
else
    echo "  BEEP already present, skipping."
fi

# 2c. BatteryML (used to confirm CALCE chemistry from upstream source)
if [ ! -d "$DATA_DIR/BatteryML" ]; then
    echo "  Cloning BatteryML (chemistry confirmation only)..."
    git clone --depth 1 https://github.com/microsoft/BatteryML.git "$DATA_DIR/BatteryML" 2>/dev/null
    echo "  BatteryML done."
else
    echo "  BatteryML already present, skipping."
fi

echo ""
echo "  Datasets:"
echo "    A) CALCE CS2     - LCO, 25C, 4 cells"
echo "    B) SNL 18650 LFP - LFP, 15C, 1 cell (~460k rows)"
echo "    C) Severson/MATR - LFP, 30C, fast-charge (~250k rows)"
echo ""

# -- 3. Run pipeline --
echo "[3/4] Running the full pipeline..."
mkdir -p "$OUT_DIR"
python3 "$WORK_DIR/pipeline.py" \
    --data-dir "$DATA_DIR" \
    --output-dir "$OUT_DIR"

# -- 4. Summary --
echo ""
echo "[4/4] Finished."
echo "  Output directory: $OUT_DIR/"
ls -lh "$OUT_DIR"/*.json 2>/dev/null
echo ""
echo "View report: cat $OUT_DIR/report.json | python3 -m json.tool"
