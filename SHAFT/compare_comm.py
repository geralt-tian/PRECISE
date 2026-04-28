#!/usr/bin/env python3
"""
textcomparison Dealer COT vs crypten SPK communicationtext
"""

print("=" * 70)
print("communicationtextcomparison: Dealer COT vs crypten SPK")
print("=" * 70)

print("""
crypten SPK text: 432 bytes (text) = 216 bytes (text)

analysis:
- crypten textcommunication (text+text)
- SPK text AND text reveal 2 text tensor
- 64bittext 8 bytes

crypten SPK text (text):
  A2B text:
    - stack + add(): create BinarySharedTensor
    - add() text S = x & y: 1 AND → 16 bytes
    - SPK text 6 ANDs (SP tensor shape=2): 6 × 32 = 192 bytes
  B2A text:
    - reveal: 8 bytes
  total: 216 bytes (text), 432 bytes (text)
""")

print("\n" + "-" * 70)
print("communicationtextcomparison (textcomparison, text)")
print("-" * 70)
print(f"{'text':<20} {'8-bit':<12} {'16-bit':<12} {'32-bit':<12} {'64-bit':<12}")
print("-" * 70)

# Dealer COT (bits)
dealer = {8: 76, 16: 156, 32: 316, 64: 636}
print(f"{'Dealer COT (bits)':<20} {dealer[8]:<12} {dealer[16]:<12} {dealer[32]:<12} {dealer[64]:<12}")

# Dealer COT (bytes)
dealer_bytes = {k: v/8 for k, v in dealer.items()}
print(f"{'Dealer COT (bytes)':<20} {dealer_bytes[8]:<12.1f} {dealer_bytes[16]:<12.1f} {dealer_bytes[32]:<12.1f} {dealer_bytes[64]:<12.1f}")

# crypten SPK (text 64-bit)
crypten_bytes = 216  # text
crypten_bits = crypten_bytes * 8
print(f"{'crypten SPK (bits)':<20} {crypten_bits:<12} {crypten_bits:<12} {crypten_bits:<12} {crypten_bits:<12}")
print(f"{'crypten SPK (bytes)':<20} {crypten_bytes:<12} {crypten_bytes:<12} {crypten_bytes:<12} {crypten_bytes:<12}")

print("\n" + "-" * 70)
print("Dealer COT text")
print("-" * 70)

for bw in [8, 16, 32, 64]:
    savings = (crypten_bits - dealer[bw]) / crypten_bits * 100
    print(f"  {bw}-bit: {savings:.1f}% text ({dealer[bw]} vs {crypten_bits} bits)")

print("\n" + "=" * 70)
print("text")
print("=" * 70)
print("""
1. crypten SPK text 64-bit text: ~1728 bits = 216 bytes (text)

2. Dealer COT communicationtext:
   - 8-bit:  76 bits = 9.5 bytes    (text 95.6%)
   - 16-bit: 156 bits = 19.5 bytes  (text 91.0%)
   - 32-bit: 316 bits = 39.5 bytes  (text 81.7%)
   - 64-bit: 636 bits = 79.5 bytes  (text 63.2%)

3. text 64-bit comparison, Dealer COT text crypten SPK
""")
