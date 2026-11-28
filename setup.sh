#!/bin/bash
# setup.sh — Installation script for Raspberry Pi 5
# ============================================================
# Run this on BOTH Raspberry Pis during initial setup.
# Usage: chmod +x setup.sh && ./setup.sh
# ============================================================

set -e

echo "============================================================"
echo "  Triple-Layer Security — Raspberry Pi 5 Setup"
echo "============================================================"
echo ""

# Check if running on Raspberry Pi
if [ -f /proc/device-tree/model ]; then
    MODEL=$(cat /proc/device-tree/model)
    echo "  Device: $MODEL"
else
    echo "  ⚠ Not running on Raspberry Pi (setup will still work)"
fi

echo ""

# ── Step 1: System packages ──
echo "[1/5] Installing system packages..."
sudo apt-get update
sudo apt-get install -y \
    python3-venv \
    python3-pip \
    python3-dev \
    cmake \
    gcc \
    g++ \
    ninja-build \
    libssl-dev \
    git \
    wireless-tools \
    iw

echo "  ✓ System packages installed"

# ── Step 2: Create Python virtual environment ──
echo ""
echo "[2/5] Creating Python virtual environment..."
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip

echo "  ✓ Virtual environment created"

# ── Step 3: Install Python packages ──
echo ""
echo "[3/5] Installing Python packages..."
pip install pycryptodome pynacl colorama

echo "  ✓ Python packages installed"

# ── Step 4: Install liboqs-python (Post-Quantum Crypto) ──
echo ""
echo "[4/5] Installing liboqs-python (this takes a few minutes)..."
echo "  Building from source for ARM64..."

if [ -d "liboqs-python" ]; then
    echo "  liboqs-python directory already exists, updating..."
    cd liboqs-python
    git pull
else
    git clone --depth=1 https://github.com/open-quantum-safe/liboqs-python
    cd liboqs-python
fi

pip install .
cd ..

echo "  ✓ liboqs-python installed"

# ── Step 5: Verify installation ──
echo ""
echo "[5/5] Verifying installation..."

python3 -c "
import sys
print(f'  Python:     {sys.version}')

try:
    from Crypto.Cipher import AES
    print('  PyCryptodome: ✓')
except ImportError:
    print('  PyCryptodome: ✗ MISSING')

try:
    import nacl
    print(f'  PyNaCl:     ✓ ({nacl.__version__})')
except ImportError:
    print('  PyNaCl:     ✗ MISSING')

try:
    import oqs
    kems = oqs.get_enabled_kem_mechanisms()
    kyber = [k for k in kems if 'yber' in k or 'KEM' in k]
    print(f'  liboqs:     ✓ (Kyber available: {kyber[:3]})')
except ImportError:
    print('  liboqs:     ✗ MISSING (PQC will use simulated fallback)')

print()
"

echo "============================================================"
echo "  ✅ SETUP COMPLETE"
echo "============================================================"
echo ""
echo "  Next steps:"
echo "  1. Activate the environment: source venv/bin/activate"
echo "  2. Enroll this device:       python3 enrollment.py enroll pi-alice"
echo "     (or pi-bob on the other Pi)"
echo "  3. Exchange public keys between the two Pis"
echo "  4. Start the server (Pi #1): python3 device_a.py"
echo "  5. Start the client (Pi #2): python3 device_b.py <server_ip>"
echo ""
