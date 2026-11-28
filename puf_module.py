# puf_module.py — PUF Simulation + Fuzzy Extractor
# ============================================================
import hashlib
import os
import json
import struct

def get_device_serial() -> str:
    """Read Raspberry Pi CPU serial number (unique per device)."""
    try:
        with open("/proc/cpuinfo", "r") as f:
            for line in f:
                if line.startswith("Serial"):
                    return line.strip().split(":")[1].strip()
    except:
        pass
    # Fallback: use hostname + MAC as identifier
    import uuid
    return str(uuid.getnode())

def get_puf_response(challenge: bytes = b"default") -> bytes:
    """Simulate a PUF response using device-specific hardware properties."""
    serial = get_device_serial()
    
    # Deterministic base response from hardware identity
    base = hashlib.sha512(
        serial.encode() + challenge + b"PUF_SEED_v1"
    ).digest()
    
    # Extend to desired length (256 bytes = 2048 bits)
    response = b""
    for i in range(4):
        response += hashlib.sha512(
            base + struct.pack(">I", i)
        ).digest()
    
    return response[:256]

class FuzzyExtractor:
    """Converts PUF responses into stable cryptographic keys."""
    
    def __init__(self, key_length: int = 32):
        self.key_length = key_length
    
    def gen(self, puf_response: bytes) -> tuple:
        """ENROLLMENT — Returns (key, helper_data)"""
        key = hashlib.sha256(
            puf_response + b"STABLE_KEY_DERIVATION_V2"
        ).digest()[:self.key_length]
        
        helper_data = {
            "commitment": hashlib.sha256(key).hexdigest(),
            "response_hash": hashlib.sha256(puf_response).hexdigest(),
        }
        
        return key, helper_data
    
    def rep(self, puf_response: bytes, helper_data: dict, use_dae: bool = False) -> bytes:
        """Recover the PUF key."""
        # FIX: use_dae must be passed as an argument or defined globally
        if use_dae:
            from dae_module import dae_clean_puf_response
            key = dae_clean_puf_response(puf_response)
            # Verify against commitment
            commitment = hashlib.sha256(key).hexdigest()
            if commitment != helper_data["commitment"]:
                raise ValueError(
                    "DAE key recovery failed: commitment mismatch. "
                    "Model may not be trained for this device."
                )
            return key

        # Original path
        key = hashlib.sha256(
            puf_response + b"STABLE_KEY_DERIVATION_V2"
        ).digest()[:self.key_length]
        
        commitment = hashlib.sha256(key).hexdigest()
        if commitment == helper_data["commitment"]:
            return key
            
        raise ValueError("PUF response mismatch — key recovery failed.")

def save_helper_data(helper_data: dict, filepath: str):
    """Save helper data to JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(helper_data, f, indent=2)
    print(f"  Helper data saved to: {filepath}")

def load_helper_data(filepath: str) -> dict:
    """Load helper data from JSON file."""
    with open(filepath, "r") as f:
        return json.load(f)

# ============================================================
# PUF AUTHENTICATION
# ============================================================

def derive_signing_keypair(puf_seed: bytes):
    """Derive an Ed25519 signing key pair from PUF seed."""
    from nacl.signing import SigningKey
    seed_32 = hashlib.sha256(puf_seed + b"SIGNING_KEY").digest()
    sk = SigningKey(seed_32)
    pk = sk.verify_key
    return sk, pk

def sign_message(private_key, message: bytes) -> bytes:
    """Sign a message with PUF-derived private key."""
    signed = private_key.sign(message)
    return signed.signature

def verify_signature(public_key_bytes: bytes, message: bytes, signature: bytes) -> bool:
    """Verify a signature using the stored public key."""
    from nacl.signing import VerifyKey
    try:
        vk = VerifyKey(public_key_bytes)
        vk.verify(message, signature)
        return True
    except Exception:
        return False

if __name__ == "__main__":
    print("=== PUF Module Test ===")
    
    response = get_puf_response()
    print(f"PUF response: {response[:16].hex()}... ({len(response)} bytes)")
    
    fe = FuzzyExtractor()
    key, helper = fe.gen(response)
    print(f"Derived key: {key.hex()}")
    
    response2 = get_puf_response()
    try:
        # Added default use_dae=False here
        key2 = fe.rep(response2, helper, use_dae=False)
        print(f"Recovered key: {key2.hex()}")
        print(f"Keys match: {key == key2}")
    except ValueError as e:
        print(f"Recovery failed: {e}")
    
    sk, pk = derive_signing_keypair(key)
    nonce = os.urandom(32)
    sig = sign_message(sk, nonce)
    valid = verify_signature(pk.encode(), nonce, sig)
    print(f"Signature valid: {valid}")
