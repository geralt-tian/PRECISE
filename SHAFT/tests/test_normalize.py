#!/usr/bin/env python3
"""
testCrypTen Normalizemodule
verifyF.normalizetextcorrect
"""
import pathlib

import torch
import torch.nn.functional as F
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import crypten as ct


def test_normalize_single_process():
    """texttest:verifyplaintexttextresulttext"""
    print("="*70)
    print("test1: textNormalizeverify")
    print("="*70)
    
    ct.init()
    
    # textrandomtext
    torch.manual_seed(42)
    
    # testtextinput
    test_cases = [
        ("Embedding vector", torch.randn(10, 512)),
        ("Batch features", torch.randn(32, 768)),
        ("Small tensor", torch.randn(5, 128)),
    ]
    
    for name, x in test_cases:
        print(f"\ntesttext: {name}, shape={x.shape}")
        print(f"  inputtext: [{x.min():.3f}, {x.max():.3f}]")
        
        # PyTorch F.normalize
        torch_result = F.normalize(x, p=2, dim=1)
        
        # CrypTen Normalize
        x_enc = ct.cryptensor(x)
        normalize_module = ct.nn.Normalize(p=2, dim=1, eps=1e-12)
        normalize_module.encrypt()  # textencrypted=Truetext
        crypten_result = normalize_module(x_enc).get_plain_text()
        
        # verifyresult
        diff = (torch_result - crypten_result).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        
        print(f"  Max difference:  {max_diff:.8f}")
        print(f"  Mean difference: {mean_diff:.8f}")
        
        #text:text
        if max_diff > 1:
            print(f"  ⚠️  text!")
            print(f"  PyTorchresulttext: {torch_result[0, :5]}")
            print(f"  CrypTenresulttext:  {crypten_result[0, :5]}")
        
        # text
        assert torch.allclose(torch_result, crypten_result, atol=1e-3), \
            f"Results don't match! Max diff: {max_diff}"
        print(f"  ✅ passed")
    
    print("\n" + "="*70)
    print("✅ texttestpassed!")
    print("="*70)


def test_normalize_plaintext():
    """testplaintexttext(text)"""
    print("\n" + "="*70)
    print("test2: plaintexttextNormalize")
    print("="*70)
    
    ct.init()
    
    x = torch.randn(8, 256)
    
    # PyTorch
    torch_result = F.normalize(x, p=2, dim=1)
    
    # CrypTen(plaintext)
    normalize_module = ct.nn.Normalize(p=2, dim=1)
    crypten_result = normalize_module(x)
    
    # verify
    diff = (torch_result - crypten_result).abs()
    print(f"Max difference: {diff.max().item():.8f}")
    
    assert torch.allclose(torch_result, crypten_result, atol=1e-6)
    print("✅ plaintexttestpassed!")


def test_normalize_properties():
    """testtext"""
    print("\n" + "="*70)
    print("test3: textverify")
    print("="*70)
    
    ct.init()
    
    x = torch.randn(20, 512)
    x_enc = ct.cryptensor(x)
    
    normalize_module = ct.nn.Normalize(p=2, dim=1)
    normalize_module.encrypt()  # textencrypted=Truetext
    normalized = normalize_module(x_enc).get_plain_text()
    
    # verify:textL2text1
    norms = torch.norm(normalized, p=2, dim=1)
    
    print(f"textL2text (text1.0):")
    print(f"  Min:  {norms.min().item():.6f}")
    print(f"  Max:  {norms.max().item():.6f}")
    print(f"  Mean: {norms.mean().item():.6f}")
    print(f"  Std:  {norms.std().item():.8f}")
    
    # text1
    # text:textCrypTentextprecisiontext,text0.2%text
    assert torch.allclose(norms, torch.ones_like(norms), atol=2e-3), \
        "Normalized vectors should have unit norm!"
    
    print("✅ textverifypassed!")
    print("   (CrypTentextprecisiontext,text±0.2%text)")


def test_edge_cases():
    """testtext"""
    print("\n" + "="*70)
    print("test4: text")
    print("="*70)
    
    ct.init()
    
    # 1. text(epstext)
    print("\n1. texttest...")
    x_zero = torch.zeros(5, 10)
    x_zero_enc = ct.cryptensor(x_zero)
    normalize = ct.nn.Normalize(p=2, dim=1, eps=1e-12)
    normalize.encrypt()  # textencrypted=Truetext
    
    try:
        result = normalize(x_zero_enc).get_plain_text()
        print(f"   textresult: {result[0, :5]}")
        print("   ✅ texterror")
    except Exception as e:
        print(f"   ❌ error: {e}")
    
    # 2. text
    print("\n2. text...")
    x = torch.randn(3, 4, 5)
    
    for dim in [0, 1, 2]:
        x_enc = ct.cryptensor(x)
        normalize = ct.nn.Normalize(p=2, dim=dim)
        normalize.encrypt()  # textencrypted=Truetext
        
        torch_result = F.normalize(x, p=2, dim=dim)
        crypten_result = normalize(x_enc).get_plain_text()
        
        assert torch.allclose(torch_result, crypten_result, atol=1e-4)
        print(f"   dim={dim}: ✅ passed")
    
    print("\n✅ texttestpassed!")


def main():
    """runtexttest"""
    print("\n" + "="*70)
    print("CrypTen Normalizemoduletesttext")
    print("="*70)
    
    try:
        test_normalize_single_process()
        test_normalize_plaintext()
        test_normalize_properties()
        test_edge_cases()
        
        print("\n" + "="*70)
        print("🎉 texttestpassed!")
        print("="*70)
        print("\n✨ F.normalize text CrypTen textverifysuccess!")
        print("   textmodeltextF.normalizetext")
        
    except Exception as e:
        print("\n" + "="*70)
        print("❌ testfailed!")
        print("="*70)
        print(f"error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

