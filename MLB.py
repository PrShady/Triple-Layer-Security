#!/usr/bin/env python3
# device_b.py — Device B (Bob / Client)
# ============================================================
# Run this on Raspberry Pi #2.
# This device acts as the CLIENT — it connects to Device A
# and participates in the security handshake.
# ============================================================

import socket
import os
import sys
import time
import struct
import hashlib
import threading
import json

from config import *
from protocol import send_message, recv_message
from puf_module import (
    get_puf_response, FuzzyExtractor, derive_signing_keypair,
    sign_message, verify_signature, load_helper_data
)
from plkg_module import PLKGKeyGenerator, simulate_channel_measurements, quantize_measurements
from pqc_module import PQCKeyExchange
from crypto_module import derive_aes_key, AESCipher
from sca_module import (
    SVMSCADetector, SCAMonitor, INA219Sampler,
    train_sca_model, SCAEvent,
    MODEL_PATH, MIN_MONITOR_SECONDS,
)

try:
    USE_DAE = True
    from dae_module import DAE_PUF_MODEL_PATH, DAE_PLKG_MODEL_PATH
    if not os.path.exists(DAE_PUF_MODEL_PATH):
        print("[WARN] dae_puf.pt not found — falling back to classic FuzzyExtractor")
        USE_DAE = False
except ImportError:
    USE_DAE = False
    print("[WARN] dae_module not found — DAE disabled")

# Abort if this fraction of Phase 3 windows flag as leakage
SCA_ABORT_THRESHOLD = 0.40

# ANSI colors
class C:
    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    END = "\033[0m"

# ============================================================
# SCA detector — loaded once at startup (same as device_a)
# ============================================================

def load_or_train_sca_detector() -> SVMSCADetector:
    """
    Load pre-trained SVM from disk.
    Falls back to synthetic training on first boot so the system
    works without collected traces.
    """
    detector = SVMSCADetector()
    if os.path.exists(MODEL_PATH):
        print(f"  {C.GREEN}✓ SCA model loaded <- {MODEL_PATH}{C.END}")
        detector.load(MODEL_PATH)
    else:
        print(f"  {C.YELLOW}[SCA] No model found — training on synthetic data...{C.END}")
        detector, metrics = train_sca_model()
        print(f"  {C.GREEN}✓ SCA model trained (CV F1={metrics['cv_f1_mean']:.3f}){C.END}")
    return detector

def print_banner():
    print(f"""{C.BLUE}{C.BOLD}
╔══════════════════════════════════════════════════════════╗
║          TRIPLE-LAYER SECURITY — DEVICE B (Bob)          ║
║              PUF + PLKG + PQC/AES-256-GCM                ║
╠══════════════════════════════════════════════════════════╣
║  Role:   CLIENT (connecting to Device A)                 ║
║  Layers: 1. PUF Authentication                           ║
║          2. PLKG Key Agreement                           ║
║          3. PQC (Kyber) Key Exchange                     ║
║          4. AES-256-GCM Encrypted Chat                   ║
╚══════════════════════════════════════════════════════════╝
{C.END}""")


def load_enrollment_data():
    """Load PUF helper data and peer's public key."""
    print(f"\n{C.YELLOW}[SETUP] Loading enrollment data...{C.END}")
    
    if not os.path.exists(HELPER_DATA_FILE):
        print(f"{C.RED}ERROR: No enrollment data found!")
        print(f"Run: python3 enrollment.py enroll pi-bob{C.END}")
        sys.exit(1)
    
    helper_data = load_helper_data(HELPER_DATA_FILE)
    if USE_DAE and "dae_commitment" not in helper_data:
        print(f"{C.YELLOW}  ⚠ dae_commitment missing in helper_data.json.")
        print(f"    Re-run: python3 enrollment.py enroll pi-bob --dae{C.END}")
    print(f"  ✓ Helper data loaded")
    
    with open(DEVICE_ID_FILE, "r") as f:
        device_id = f.read().strip()
    print(f"  ✓ Device ID: {device_id}")
    
    if not os.path.exists(PEER_PUBKEY_FILE):
        print(f"{C.RED}ERROR: Peer public key not found!")
        print(f"Import it: python3 enrollment.py import <peer_key_file>{C.END}")
        sys.exit(1)
    
    with open(PEER_PUBKEY_FILE, "rb") as f:
        peer_pubkey = f.read()
    print(f"  ✓ Peer public key loaded ({len(peer_pubkey)} bytes)")
    
    return helper_data, device_id, peer_pubkey


def phase1_authenticate(sock, helper_data, device_id, peer_pubkey):
    """
    Phase 1: Mutual PUF Authentication
    
    Bob (client) flow:
    1. Send challenge to Alice → receive signature → verify
    2. Receive challenge from Alice → sign with PUF key → send signature
    """
    print(f"\n{C.BOLD}{'='*60}")
    print(f"  PHASE 1: PUF AUTHENTICATION")
    print(f"{'='*60}{C.END}")
    
    # Re-derive PUF signing key
    print(f"  {C.CYAN}Extracting PUF response...{C.END}")
    # Load hardware PUF root key from ESP32
    try:
        with open('/home/pi_bob/bob_Hs/debugb_v2/bob_puf.txt', 'r') as f:
            puf_key_hex = f.read().strip()
        puf_key = bytes.fromhex(puf_key_hex)
        print(f"  [DEBUG] Loaded puf_key hex: {puf_key.hex()}")
        print(f"  [DEBUG] Loaded puf_key length: {len(puf_key)}")
        print(f"  {C.CYAN}Loading hardware PUF key from ESP32...{C.END}")
    except FileNotFoundError:
        print(f"  {C.RED}✗ ERROR: ESP32 root key not found!{C.END}")
        print(f"  {C.RED}  Run: scp from Alice first{C.END}")
        return False

    # Use fuzzy extractor to get stable key from noisy PUF response
    #fe = FuzzyExtractor()
    #puf_key_stable = fe.rep(puf_key, helper_data)
    sk, pk = derive_signing_keypair(puf_key)
    print(f"  {C.GREEN}✓ Hardware PUF key loaded, signing key derived{C.END}")
    # Export Bob's public key for Alice
    bob_pubkey_bytes = bytes(pk)
    with open('/home/pi_bob/bob_Hs/debugb_v2/bob_pubkey.hex', 'w') as f:
        f.write(bob_pubkey_bytes.hex())
    print(f"  [DEBUG] Exported Bob public key to /tmp/bob_pubkey.hex")
    print(f"  {C.GREEN}✓ PUF key recovered, signing key derived{C.END}")
    
    # Step 1: Send challenge to Alice
    our_challenge = os.urandom(NONCE_BYTES)
    send_message(sock, MSG_AUTH_CHALLENGE, our_challenge)
    print(f"  {C.CYAN}Sent challenge to Alice{C.END}")
    
    # Receive Alice's signature
    msg_type, auth_data = recv_message(sock)
    if msg_type != MSG_AUTH_RESPONSE:
        raise ValueError(f"Protocol error: expected AUTH_RESPONSE, got {msg_type}")
    peer_id, peer_sig = auth_data.split(b"|", 1)
    
    # Verify Alice's signature
    valid = verify_signature(peer_pubkey, our_challenge, peer_sig)
    if not valid:
        send_message(sock, MSG_AUTH_FAIL)
        print(f"  {C.RED}✗ Alice's signature is INVALID — possible impersonation!{C.END}")
        return False
    print(f"  {C.GREEN}✓ Alice verified: {peer_id.decode()}{C.END}")
    
    # Step 2: Receive Alice's challenge, sign it
    msg_type, challenge_from_alice = recv_message(sock)
    if msg_type != MSG_AUTH_CHALLENGE:
        raise ValueError(f"Protocol error: expected AUTH_CHALLENGE, got {msg_type}")    
    signature = sign_message(sk, challenge_from_alice)
    send_message(sock, MSG_AUTH_RESPONSE, 
                 device_id.encode() + b"|" + signature)
    print(f"  {C.GREEN}✓ Signed Alice's challenge → sent signature{C.END}")
    
    # Wait for Alice's verification result
    msg_type, _ = recv_message(sock)
    if msg_type == MSG_AUTH_OK:
        print(f"  {C.GREEN}{C.BOLD}✓ MUTUAL AUTHENTICATION SUCCESSFUL{C.END}")
        return True
    else:
        print(f"  {C.RED}✗ Alice rejected our authentication{C.END}")
        return False


def phase2_plkg(sock, peer_ip):
    """
    Phase 2: PLKG Key Agreement
    """
    print(f"\n{C.BOLD}{'='*60}")
    print(f"  PHASE 2: PLKG KEY AGREEMENT")
    print(f"{'='*60}{C.END}")
    
    # Wait for Alice's start signal
    msg_type, _ = recv_message(sock)
    if msg_type != MSG_PLKG_START:
        raise ValueError(f"Protocol error: expected MSG_PLKG_START, got {msg_type}")
    plkg = PLKGKeyGenerator("bob", peer_ip)
    
    # Measure channel  
    plkg.measure_channel(num_samples=50)
    plkg.quantize()
    
    # Signal ready
    send_message(sock, MSG_PLKG_DONE)
    
    # Exchange syndromes
    msg_type, peer_syndrome = recv_message(sock)
    if msg_type != MSG_PLKG_DATA:
        raise ValueError(f"Protocol error: expected PLKG_DATA, got {msg_type}")    
    our_syndrome = plkg.get_syndrome()
    send_message(sock, MSG_PLKG_DATA, our_syndrome)
    
    # Reconcile and amplify
    plkg.reconcile(peer_syndrome)
    
    msg_type, session_ctx = recv_message(sock)
    if msg_type != MSG_PLKG_DATA:
        raise ValueError(f"Protocol error: expected MSG_PLKG_DATA, got {msg_type}")
    plkg_key = plkg.amplify(session_ctx)
    mode_tag = "DAE" if USE_DAE else "Classic"    
    print(f"  {C.GREEN}{C.BOLD}✓ PLKG key generated: {plkg_key.hex()}{C.END}")
    return plkg_key


# ============================================================
# Phase 3 — PQC Encapsulation  (Bob's flow)  ← SCA monitored
# ============================================================

def phase3_pqc(sock, sca_detector: SVMSCADetector):
    """
    Bob's PQC flow — opposite of Alice's:
      1. Receive Alice's Kyber public key.
      2. Encapsulate → (ciphertext, shared_secret).   ← SCA monitored
      3. Send ciphertext to Alice.
      4. pqc_key = shared_secret (no decapsulation needed on Bob's side).

    Returns: (pqc_key: bytes, sca_report: dict)
    """
    print(f"\n{C.BOLD}{'='*60}")
    print(f"  PHASE 3: PQC ENCAPSULATION (KYBER)  +  SCA MONITOR")
    print(f"{'='*60}{C.END}")

    pqc        = PQCKeyExchange()
    sca_alerts = []

    def on_sca_alert(event: SCAEvent):
        sca_alerts.append(event)
        print(f"  {C.RED}{C.BOLD}⚠  SCA ALERT: {event}{C.END}")

    # Receive Alice's public key BEFORE starting the monitor so the
    # network wait doesn't burn unnecessary measurement windows.
    msg_type, alice_public_key = recv_message(sock)
    assert msg_type == MSG_PQC_PUBKEY, f"Expected PQC_PUBKEY, got {msg_type}"
    print(f"  {C.CYAN}Received Alice's public key ({len(alice_public_key)} bytes){C.END}")

    sampler = INA219Sampler()

    with SCAMonitor(
        detector=sca_detector,
        sampler=sampler,
        alert_callback=on_sca_alert,
        min_monitor_seconds=MIN_MONITOR_SECONDS,   # ← ensures ~20 windows collected
    ) as monitor:

        # Encapsulate under SCA surveillance.
        # This is the cryptographically sensitive step on Bob's side:
        # encapsulation uses Alice's public key and Bob's ephemeral
        # randomness to produce a ciphertext + shared secret.
        # Power spikes here can reveal the ephemeral randomness.
        print(f"  {C.CYAN}Encapsulating (SCA-monitored)...{C.END}")
        ciphertext, pqc_key = pqc.encapsulate(alice_public_key)

        send_message(sock, MSG_PQC_CIPHERTEXT, ciphertext)
        print(f"  {C.GREEN}✓ Ciphertext sent ({len(ciphertext)} bytes){C.END}")

        # Encapsulation completes in ~2 ms.  The context manager __exit__
        # now holds for MIN_MONITOR_SECONDS so the background sampler
        # collects enough windows for a statistically valid SVM verdict.
        print(f"  {C.CYAN}Collecting power traces for SCA analysis "
              f"({MIN_MONITOR_SECONDS:.0f}s)...{C.END}")

    # context manager __exit__ waited for min duration then called stop()
    sca_report = monitor.session_report()
    sampler.close()

    print(f"  {C.GREEN}[SCA] Phase 3 PQC Encapsulation: ✓ CLEAN{C.END}"
          if sca_report["clean_session"] else
          f"  {C.RED}[SCA] Phase 3 PQC Encapsulation: ⚠ LEAKAGE DETECTED{C.END}")
    print(f"       Windows checked : {sca_report['total_windows']}")
    print(f"       Leakage windows : {sca_report['leakage_windows']}"
          f"  ({sca_report['leakage_fraction']:.1%})")
    print(f"  {C.GREEN}{C.BOLD}✓ PQC shared secret: {pqc_key.hex()[:32]}...{C.END}")
    return pqc_key, sca_report


# ============================================================
# Phase 3.5 — SCA Report + Abort Gate  (Bob's flow)
# ============================================================

def phase3_5_sca_report(sca_report: dict) -> bool:
    """
    Print the SCA session report and decide whether to abort.

    NOTE: Bob does NOT send MSG_AUTH_FAIL on abort — that message
    flows server→client only.  Bob simply returns False and main()
    closes the socket, which Alice will detect as a ConnectionError.

    Returns True  -> clean, proceed
            False -> leakage detected, abort
    """
    print(f"\n{C.BOLD}{'='*60}")
    print(f"  PHASE 3.5: SCA SESSION REPORT")
    print(f"{'='*60}{C.END}")

    total    = sca_report["total_windows"]
    leakage  = sca_report["leakage_windows"]
    fraction = sca_report["leakage_fraction"]
    alerts   = sca_report["alert_count"]

    print(f"  Windows analysed : {total}")
    print(f"  Leakage windows  : {leakage}  ({fraction:.1%})")
    print(f"  Alert count      : {alerts}")

    if sca_report["clean_session"]:
        print(f"  {C.GREEN}{C.BOLD}✓ SCA: CLEAN SESSION — no leakage patterns detected{C.END}")
        return True

    for evt_str in sca_report["events"]:
        print(f"  {C.RED}  {evt_str}{C.END}")

    if fraction >= SCA_ABORT_THRESHOLD:
        print(f"\n  {C.RED}{C.BOLD}"
              f"✗ SCA ABORT: leakage {fraction:.1%} >= threshold {SCA_ABORT_THRESHOLD:.0%}"
              f"{C.END}")
        print(f"  {C.RED}  Possible side-channel attack on THIS device.{C.END}")
        print(f"  {C.RED}  Aborting and closing connection.{C.END}")
        return False

    print(f"  {C.YELLOW}⚠  Anomalies below abort threshold — proceeding with caution.{C.END}")
    return True


def phase4_derive_key(sock, plkg_key, pqc_key):
    """
    Phase 4: Derive final AES-256 key from PLKG + PQC via HKDF.
    Bob receives Alice's salt to derive the same session_id.
    """
    print(f"\n{C.BOLD}{'='*60}")
    print(f"  PHASE 4: KEY DERIVATION (HKDF)")
    print(f"{'='*60}{C.END}")
    
    # Receive salt from Alice to ensure both sides use same session_id
    msg_type, salt = recv_message(sock)
    if msg_type != MSG_KEY_READY:
        raise ValueError(f"Protocol error: expected MSG_KEY_READY, got {msg_type}")
    session_id = hashlib.sha256(
        plkg_key + pqc_key + salt
    ).digest()
    
    aes_key = derive_aes_key(plkg_key, pqc_key, session_id)
    
    print(f"  PLKG key (128-bit): {plkg_key.hex()}")
    print(f"  PQC key  (256-bit): {pqc_key.hex()[:32]}...")
    print(f"  {C.GREEN}{C.BOLD}✓ AES-256 key: {aes_key.hex()}{C.END}")
    
    return aes_key


def phase5_secure_chat(sock, aes_key):
    """
    Phase 5: Real-time encrypted chat using AES-256-GCM.
    """
    print(f"\n{C.BOLD}{'='*60}")
    print(f"  PHASE 5: SECURE CHAT (AES-256-GCM)")
    print(f"{'='*60}{C.END}")
    print(f"  {C.GREEN}All messages are encrypted with AES-256-GCM{C.END}")
    print(f"  Type your message and press Enter. Type 'quit' to exit.\n")
    
    cipher = AESCipher(aes_key)
    # SEQUENCE NUMBER TRACKING (NEW)
    bob_last_seq = 0        # Track last received sequence from Alice
    bob_send_seq = 0        # Track Bob's outgoing sequence numbers
    bob_replay_counter = 0
    REPLAY_THRESHOLD = 2
    running = True
    
    def receive_messages():
        """Background thread to receive and decrypt messages."""
        nonlocal running, bob_last_seq, bob_replay_counter
        while running:
            try:
                msg_type, encrypted_payload = recv_message(sock)
                
                if msg_type == MSG_QUIT:
                    print(f"\n  {C.YELLOW}[Alice has left the chat]{C.END}")
                    running = False
                    break
                if msg_type == MSG_CHAT:
                    try:
                        plaintext = cipher.decrypt_text(encrypted_payload)
        
                        # PARSE MESSAGE WITH SEQUENCE NUMBER (NEW)
                        msg_obj = json.loads(plaintext)
                        seq = msg_obj.get("seq", 0)
                        text = msg_obj.get("text", "")
        
                        # CHECK FOR REPLAY ATTACK (NEW)
                        if seq <= bob_last_seq:
                            bob_replay_counter += 1
                            print(f"\r  {C.RED}✗ REPLAY ATTACK DETECTED! (attempt {bob_replay_counter}/{REPLAY_THRESHOLD}){C.END}")
                            print(f"  {C.RED}  Received seq {seq}, expected > {bob_last_seq}{C.END}")

                            if bob_replay_counter >= REPLAY_THRESHOLD:
                                print(f"  {C.RED}{C.BOLD}✗ REPLAY THRESHOLD EXCEEDED — TERMINATING SESSION{C.END}")
                                running = False
                                try:
                                    send_message(sock, MSG_QUIT)
                                except:
                                    pass
                                break

                            print(f"  {C.GREEN}[You]{C.END} ", end="", flush=True)
                            continue  # Skip this message
        
                        # UPDATE SEQUENCE TRACKER (NEW)
                        bob_last_seq = seq
        
                        # DISPLAY MESSAGE (same as before, but use 'text' instead of 'plaintext')
                        print(f"\r  {C.CYAN}{C.BOLD}[Alice]{C.END} {text}")
                        print(f"  {C.GREEN}[You]{C.END} ", end="", flush=True)
        
                    except ValueError as e:
                        print(f"\n  {C.RED}{C.BOLD}⚠ TAMPERED MESSAGE DETECTED: {e}{C.END}")
                        print(f"  {C.RED}{C.BOLD}✗ INTEGRITY VIOLATION — TERMINATING SESSION IMMEDIATELY{C.END}")
                        running = False
                        try:
                            send_message(sock, MSG_QUIT)
                        except:
                            pass
                        break
                    except json.JSONDecodeError as e:
                        print(f"\n  {C.RED}⚠ INVALID MESSAGE FORMAT: {e}{C.END}")
            except ConnectionError:
                print(f"\n  {C.RED}[Connection lost]{C.END}")
                running = False
                break
            except Exception as e:
                if running:
                    print(f"\n  {C.RED}[Error: {e}]{C.END}")
                break
    # Synchronize ready state BEFORE starting receiver thread
    send_message(sock, MSG_KEY_READY)
    msg_type, _ = recv_message(sock)  # Wait for Alice's ready
    
    # Start receiver thread AFTER handshake is complete
    recv_thread = threading.Thread(target=receive_messages, daemon=True)
    recv_thread.start()
    
    print(f"  {C.GREEN}{C.BOLD}━━━ SECURE CHANNEL ESTABLISHED ━━━{C.END}\n")
    
    while running:
        try:
            print(f"  {C.GREEN}[You]{C.END} ", end="", flush=True)
            user_input = input()
            
            if not user_input:
                continue
            
            if user_input.lower() == "quit":
                send_message(sock, MSG_QUIT)
                running = False
                print(f"  {C.YELLOW}[Chat ended]{C.END}")
                break
            # INCREMENT SEQUENCE NUMBER (NEW)
            bob_send_seq += 1

            # CREATE MESSAGE WITH SEQUENCE (NEW)
            msg_obj = {
                "seq": bob_send_seq,
                "text": user_input
            }

            # Encrypt and send
            encrypted = cipher.encrypt_text(json.dumps(msg_obj))
            send_message(sock, MSG_CHAT, encrypted)
            
        except (KeyboardInterrupt, EOFError):
            send_message(sock, MSG_QUIT)
            running = False
            print(f"\n  {C.YELLOW}[Chat ended]{C.END}")
            break
    
    recv_thread.join(timeout=2)


def main():
    print_banner()

    # ── Load SCA detector ──────────────────────────────────
    print(f"\n{C.YELLOW}[SCA] Loading SCA detector...{C.END}")
    sca_detector = load_or_train_sca_detector()   

    # Load enrollment data
    helper_data, device_id, peer_pubkey = load_enrollment_data()
    
    # Determine server IP
    server_ip = SERVER_IP
    if len(sys.argv) > 1:
        server_ip = sys.argv[1]
    
    # Connect to Device A
    print(f"\n{C.YELLOW}[CLIENT] Connecting to Device A at {server_ip}:{SERVER_PORT}...{C.END}")
    
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(10)
    
    try:
        sock.connect((server_ip, SERVER_PORT))
    except (ConnectionRefusedError, socket.timeout) as e:
        print(f"{C.RED}ERROR: Could not connect to {server_ip}:{SERVER_PORT}")
        print(f"  {e}")
        print(f"  Make sure Device A is running first!{C.END}")
        sys.exit(1)
    
    sock.settimeout(None)
    print(f"  {C.GREEN}✓ Connected to Device A{C.END}")
    
    try:
        # ── Phase 1: PUF Authentication ──
        if not phase1_authenticate(sock, helper_data, device_id, peer_pubkey):
            print(f"{C.RED}ABORTING: Authentication failed{C.END}")
            sock.close()
            return
        
        # ── Phase 2: PLKG Key Agreement ──
        plkg_key = phase2_plkg(sock, server_ip)
        
        # ── Phase 3: PQC Encapsulation  (SCA-monitored) ───
        pqc_key, sca_report = phase3_pqc(sock, sca_detector)

        # ── Phase 3.5: SCA Abort Gate ─────────────────────
        # NOTE: Bob does not pass sock here — Bob never sends
        # MSG_AUTH_FAIL; it just closes the connection on abort.
        if not phase3_5_sca_report(sca_report):
            print(f"{C.RED}ABORTING: SCA leakage threshold exceeded{C.END}")
            return
        
        # ── Phase 4: Key Derivation ──
        aes_key = phase4_derive_key(sock, plkg_key, pqc_key)
        
        # ── Phase 5: Encrypted Chat ──
        phase5_secure_chat(sock, aes_key)
        
    except Exception as e:
        print(f"\n{C.RED}ERROR: {e}{C.END}")
        import traceback
        traceback.print_exc()
    finally:
        sock.close()
        print(f"\n{C.YELLOW}[CLIENT] Disconnected{C.END}")


if __name__ == "__main__":
    main()
