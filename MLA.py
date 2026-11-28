#!/usr/bin/env python3
# device_a.py — Device A (Alice / Server)
# ============================================================
# Run this on Raspberry Pi #1.
# This device acts as the SERVER — it listens for connections
# from Device B and manages the security handshake.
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
    MODEL_PATH, DATASET_PATH, MIN_MONITOR_SECONDS,
)

# Abort handshake if this fraction of Phase 3 windows flag as leakage
SCA_ABORT_THRESHOLD = 0.40
try:
    USE_DAE = True
    from dae_module import DAE_PUF_MODEL_PATH, DAE_PLKG_MODEL_PATH
    if not os.path.exists(DAE_PUF_MODEL_PATH):
        print("[WARN] dae_puf.pt not found — falling back to classic FuzzyExtractor")
        USE_DAE = False
except ImportError:
    USE_DAE = False
    print("[WARN] dae_module not found — DAE disabled")
# ANSI colors for terminal output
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
# SCA detector — loaded once at startup
# ============================================================

def load_or_train_sca_detector() -> SVMSCADetector:
    """
    Load pre-trained SVM from disk.
    If no model file exists, train one on synthetic data so the
    system still works on first boot without real traces.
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
    print(f"""{C.CYAN}{C.BOLD}
╔══════════════════════════════════════════════════════════╗
║          TRIPLE-LAYER SECURITY — DEVICE A (Alice)        ║
║              PUF + PLKG + PQC/AES-256-GCM                ║
╠══════════════════════════════════════════════════════════╣
║  Role:   SERVER (listening for Device B)                 ║
║  Layers: 1. PUF Authentication                           ║
║          2. PLKG Key Agreement                           ║
║          3. PQC (Kyber) Key Exchange                     ║
║          4. AES-256-GCM Encrypted Chat                   ║
╚══════════════════════════════════════════════════════════╝
{C.END}""")


def load_enrollment_data():
    """Load PUF helper data and peer's public key."""
    print(f"\n{C.YELLOW}[SETUP] Loading enrollment data...{C.END}")
    
    # Load helper data
    if not os.path.exists(HELPER_DATA_FILE):
        print(f"{C.RED}ERROR: No enrollment data found!")
        print(f"Run: python3 enrollment.py enroll pi-alice{C.END}")
        sys.exit(1)
    
    helper_data = load_helper_data(HELPER_DATA_FILE)
    print(f"  ✓ Helper data loaded")

    if USE_DAE and "dae_commitment" not in helper_data:
        print(f"{C.YELLOW}  ⚠ dae_commitment missing in helper_data.json.")
        print(f"    Re-run: python3 enrollment.py enroll pi-alice --dae{C.END}")
    
    # Load device ID
    with open(DEVICE_ID_FILE, "r") as f:
        device_id = f.read().strip()
    print(f"  ✓ Device ID: {device_id}")
    
    # Load peer's public key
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
    
    Alice (server) flow:
    1. Receive challenge from Bob → sign with PUF key → send signature
    2. Send challenge to Bob → receive signature → verify
    """
    print(f"\n{C.BOLD}{'='*60}")
    print(f"  PHASE 1: PUF AUTHENTICATION")
    print(f"{'='*60}{C.END}")
    
    # Re-derive PUF signing key
    print(f"  {C.CYAN}Extracting PUF response...{C.END}")
    # Read ESP32 hardware PUF root key from file
    try:
        with open('/home/pi_alice/alice_HS/debug_v2/alice_puf.txt', 'r') as f:
            puf_key_hex = f.read().strip()
        puf_key = bytes.fromhex(puf_key_hex)
        print(f"  [DEBUG] Loaded puf_key hex: {puf_key.hex()}")
        print(f"  [DEBUG] Loaded puf_key length: {len(puf_key)}")
        print(f"  {C.CYAN}Loading hardware PUF key from ESP32...{C.END}")
    except FileNotFoundError:
        print(f"  {C.RED}✗ ERROR: ESP32 root key not found!{C.END}")
        print(f"  {C.RED}  Run: python3 read_puf_key.py on this Pi first{C.END}")
        return False

    # Use fuzzy extractor to get stable key from noisy PUF response
    #fe = FuzzyExtractor()
    #puf_key_stable = fe.rep(puf_key, helper_data)
    sk, pk = derive_signing_keypair(puf_key)
    print(f"  {C.GREEN}✓ Hardware PUF key loaded, signing key derived{C.END}")
    # Export Alice's public key for Bob
    alice_pubkey_bytes = bytes(pk)
    with open('/home/pi_alice/alice_HS/debug_v2/alice_pubkey.txt', 'w') as f:
        f.write(alice_pubkey_bytes.hex())
    print(f"  [DEBUG] Exported Alice public key to /tmp/alice_pubkey.txt")
    print(f"  {C.GREEN}✓ PUF key recovered, signing key derived{C.END}")
    
    
    # Step 1: Receive Bob's challenge, sign it
    msg_type, challenge_from_bob = recv_message(sock)
    if msg_type != MSG_AUTH_CHALLENGE:
        raise ValueError(f"Protocol error: expected AUTH_CHALLENGE, got {msg_type}")
    signature = sign_message(sk, challenge_from_bob)
    send_message(sock, MSG_AUTH_RESPONSE, 
                 device_id.encode() + b"|" + signature)
    print(f"  {C.GREEN}✓ Signed Bob's challenge → sent signature{C.END}")
    
    # Step 2: Send our challenge to Bob
    our_challenge = os.urandom(NONCE_BYTES)
    send_message(sock, MSG_AUTH_CHALLENGE, our_challenge)
    
    # Receive Bob's signature
    msg_type, auth_data = recv_message(sock)
    if msg_type != MSG_AUTH_RESPONSE:
        raise ValueError(f"Protocol error: expected AUTH_RESPONSE, got {msg_type}")
    peer_id, peer_sig = auth_data.split(b"|", 1)
    
    # Verify Bob's signature
    valid = verify_signature(peer_pubkey, our_challenge, peer_sig)
    
    if valid:
        send_message(sock, MSG_AUTH_OK)
        print(f"  {C.GREEN}{C.BOLD}✓ MUTUAL AUTHENTICATION SUCCESSFUL{C.END}")
        print(f"  {C.GREEN}  Peer device: {peer_id.decode()}{C.END}")
        return True
    else:
        send_message(sock, MSG_AUTH_FAIL)
        print(f"  {C.RED}✗ AUTHENTICATION FAILED — peer signature invalid!{C.END}")
        return False


def phase2_plkg(sock, peer_ip):
    """
    Phase 2: PLKG Key Agreement
    
    Both devices measure the channel simultaneously and derive
    a shared 128-bit key from the wireless channel.
    """
    print(f"\n{C.BOLD}{'='*60}")
    print(f"  PHASE 2: PLKG KEY AGREEMENT")
    print(f"{'='*60}{C.END}")
    
    plkg = PLKGKeyGenerator("alice", peer_ip)
    
    # Signal Bob to start measuring
    send_message(sock, MSG_PLKG_START)
    
    # Measure channel
    plkg.measure_channel(num_samples=50)
    plkg.quantize()
    
    # Wait for Bob's ready signal
    msg_type, _ = recv_message(sock)
    if msg_type != MSG_PLKG_DONE:
        raise ValueError(f"Protocol error: expected PLKG_DONE, got {msg_type}")    
    # Exchange syndromes for reconciliation
    our_syndrome = plkg.get_syndrome()
    send_message(sock, MSG_PLKG_DATA, our_syndrome)
    
    msg_type, peer_syndrome = recv_message(sock)
    if msg_type != MSG_PLKG_DATA:
        raise ValueError(f"Protocol error: expected PLKG_DATA, got {msg_type}")
    
    # Reconcile and amplify
    plkg.reconcile(peer_syndrome)
    session_ctx = os.urandom(16)
    send_message(sock, MSG_PLKG_DATA, session_ctx)
    plkg_key = plkg.amplify(session_ctx)
    
    print(f"  {C.GREEN}{C.BOLD}✓ PLKG key generated: {plkg_key.hex()}{C.END}")
    return plkg_key


def phase3_pqc(sock, sca_detector: SVMSCADetector):
    """
    Kyber key-gen and decapsulation run inside an SCAMonitor
    context manager.  The monitor samples the INA219 in a
    background thread throughout both operations.

    Returns: (pqc_key: bytes, sca_report: dict)
    """
    print(f"\n{C.BOLD}{'='*60}")
    print(f"  PHASE 3: PQC KEY EXCHANGE (KYBER)  +  SCA MONITOR")
    print(f"{'='*60}{C.END}")

    pqc = PQCKeyExchange()
    sca_alerts = []

    def on_sca_alert(event: SCAEvent):
        sca_alerts.append(event)
        print(f"  {C.RED}{C.BOLD}⚠  SCA ALERT: {event}{C.END}")

    sampler = INA219Sampler()

    with SCAMonitor(
        detector=sca_detector,
        sampler=sampler,
        alert_callback=on_sca_alert,
        min_monitor_seconds=MIN_MONITOR_SECONDS,   # ← ensures ~20 windows collected
    ) as monitor:

        # Key-gen under SCA surveillance
        print(f"  {C.CYAN}Generating Kyber-768 key pair (SCA-monitored)...{C.END}")
        public_key = pqc.generate_keypair()

        send_message(sock, MSG_PQC_PUBKEY, public_key)
        print(f"  {C.GREEN}✓ Public key sent ({len(public_key)} bytes){C.END}")

        # Receive ciphertext + decapsulate under SCA surveillance
        msg_type, ciphertext = recv_message(sock)
        assert msg_type == MSG_PQC_CIPHERTEXT
        print(f"  {C.CYAN}Received ciphertext ({len(ciphertext)} bytes){C.END}")

        print(f"  {C.CYAN}Decapsulating (SCA-monitored)...{C.END}")
        pqc_key = pqc.decapsulate(ciphertext)

        # Crypto ops finish in ~5 ms.  The context manager __exit__ now
        # holds for MIN_MONITOR_SECONDS so the background sampler thread
        # can collect enough windows for a statistically valid SVM verdict.
        print(f"  {C.CYAN}Collecting power traces for SCA analysis "
              f"({MIN_MONITOR_SECONDS:.0f}s)...{C.END}")

    # context manager __exit__ waited for min duration then called stop()
    sca_report = monitor.session_report()
    sampler.close()

    print(f"  {C.GREEN}[SCA] Phase 3 PQC KeyExchange: ✓ CLEAN{C.END}"
          if sca_report["clean_session"] else
          f"  {C.RED}[SCA] Phase 3 PQC KeyExchange: ⚠ LEAKAGE DETECTED{C.END}")
    print(f"       Windows checked : {sca_report['total_windows']}")
    print(f"       Leakage windows : {sca_report['leakage_windows']}"
          f"  ({sca_report['leakage_fraction']:.1%})")
    print(f"  {C.GREEN}{C.BOLD}✓ PQC shared secret: {pqc_key.hex()[:32]}...{C.END}")
    return pqc_key, sca_report


# ============================================================
# Phase 3.5 — SCA Report + Abort Gate
# ============================================================

def phase3_5_sca_report(sock, sca_report: dict) -> bool:
    """
    Print the SCA session report.  Aborts if leakage fraction
    exceeds SCA_ABORT_THRESHOLD.

    Returns True  -> session clean, proceed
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
        print(f"  {C.RED}  Possible side-channel attack in progress.{C.END}")
        print(f"  {C.RED}  Aborting handshake.{C.END}")
        send_message(sock, MSG_AUTH_FAIL)
        return False

    print(f"  {C.YELLOW}⚠  Anomalies below abort threshold — proceeding with caution.{C.END}")
    return True



def phase4_derive_key(sock, plkg_key, pqc_key):
    """
    Phase 4: Derive final AES-256 key from PLKG + PQC via HKDF.
    Alice generates session_id and sends it to Bob so both use the same value.
    """
    print(f"\n{C.BOLD}{'='*60}")
    print(f"  PHASE 4: KEY DERIVATION (HKDF)")
    print(f"{'='*60}{C.END}")
    
    # Session ID derived from shared values + random salt
    # Alice generates and sends to Bob to ensure both match
    salt = os.urandom(16)
    session_id = hashlib.sha256(
        plkg_key + pqc_key + salt
    ).digest()
    send_message(sock, MSG_KEY_READY, salt)
    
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
    # Add sequence number tracking
    alice_last_seq = 0  # Track last received sequence
    alice_send_seq = 0  # Track outgoing sequence
    alice_replay_counter=0
    REPLAY_THRESHOLD=3
    cipher = AESCipher(aes_key)
    running = True
    
    def receive_messages():
        """Background thread to receive and decrypt messages."""
        nonlocal running, alice_last_seq, alice_replay_counter
        while running:
            try:
                msg_type, encrypted_payload = recv_message(sock)
                
                if msg_type == MSG_QUIT:
                    print(f"\n  {C.YELLOW}[Bob has left the chat]{C.END}")
                    running = False
                    break
                
                if msg_type == MSG_CHAT:
                    try:
                        plaintext = cipher.decrypt_text(encrypted_payload)
                        # Parse message with sequence number
                        msg_obj = json.loads(plaintext)
                        seq = msg_obj.get("seq", 0)
                        text = msg_obj.get("text", "")
                        # Check sequence number
                        if seq <= alice_last_seq:
                            alice_replay_counter += 1
                            print(f"\r  {C.RED}✗ REPLAY DETECTED (seq {seq} ≤ {alice_last_seq}){C.END}")

                            if alice_replay_counter >= REPLAY_THRESHOLD:
                                print(f"  {C.RED}{C.BOLD}✗ REPLAY THRESHOLD EXCEEDED — TERMINATING SESSION{C.END}")
                                running = False
                                try:
                                    send_message(sock, MSG_QUIT)
                                except:
                                    pass
                                break

                            print(f"  {C.GREEN}[You]{C.END} ", end="", flush=True)
                            continue

                        alice_last_seq = seq
                        print(f"\r  {C.BLUE}{C.BOLD}[Bob]{C.END} {text}")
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
            except ConnectionError:
                print(f"\n  {C.RED}[Connection lost]{C.END}")
                running = False
                break
            except Exception as e:
                if running:
                    print(f"\n  {C.RED}[Error: {e}]{C.END}")
                break
    
    # Synchronize ready state BEFORE starting receiver thread
    msg_type, _ = recv_message(sock)  # Wait for Bob's ready
    send_message(sock, MSG_KEY_READY)  # Confirm to Bob
    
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
            # Increment sequence number
            alice_send_seq += 1
            # Create message with sequence
            msg_obj = {
                "seq": alice_send_seq,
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

    print(f"\n{C.YELLOW}[SCA] Loading SCA detector...{C.END}")
    sca_detector = load_or_train_sca_detector()

    helper_data, device_id, peer_pubkey = load_enrollment_data()
    
    # Load enrollment data
    helper_data, device_id, peer_pubkey = load_enrollment_data()
    
    # Start server
    print(f"\n{C.YELLOW}[SERVER] Starting on {SERVER_IP}:{SERVER_PORT}...{C.END}")
    
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    
    try:
        server_sock.bind(("0.0.0.0", SERVER_PORT))
    except OSError as e:
        print(f"{C.RED}ERROR: Could not bind to port {SERVER_PORT}: {e}{C.END}")
        print(f"Try: sudo lsof -i :{SERVER_PORT}  (to see what's using it)")
        sys.exit(1)
    
    server_sock.listen(1)
    print(f"  {C.GREEN}✓ Listening for Device B connections...{C.END}")
    print(f"  {C.CYAN}(Waiting for Bob to connect){C.END}\n")
    
    conn, addr = server_sock.accept()
    peer_ip = addr[0]
    print(f"  {C.GREEN}✓ Device B connected from {peer_ip}:{addr[1]}{C.END}")
    
    try:
        # ── Phase 1: PUF Authentication ──
        if not phase1_authenticate(conn, helper_data, device_id, peer_pubkey):
            print(f"{C.RED}ABORTING: Authentication failed{C.END}")
            conn.close()
            return
        
        # ── Phase 2: PLKG Key Agreement ──
        plkg_key = phase2_plkg(conn, peer_ip)
        
        # ── Phase 3: PQC Key Exchange ──
        pqc_key, sca_report = phase3_pqc(conn, sca_detector)   
        # Phase 3.5 — SCA gate
        if not phase3_5_sca_report(conn, sca_report):
            print(f"{C.RED}ABORTING: SCA leakage threshold exceeded{C.END}")
            conn.close()
            return

        # ── Phase 4: Key Derivation ──
        aes_key = phase4_derive_key(conn, plkg_key, pqc_key)

        # ── Phase 5: Encrypted Chat ──
        phase5_secure_chat(conn, aes_key)
        
    except Exception as e:
        print(f"\n{C.RED}ERROR: {e}{C.END}")
        import traceback
        traceback.print_exc()
    finally:
        conn.close()
        server_sock.close()
        print(f"\n{C.YELLOW}[SERVER] Shutdown complete{C.END}")


if __name__ == "__main__":
    main()
