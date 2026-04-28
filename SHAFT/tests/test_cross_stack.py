#!/usr/bin/env python3
"""
test CrypTen Cross text Stack module

testtext:
1. Cross moduletextcorrecttext(comparison torch.cross)
2. Stack moduletextcorrecttext(comparison torch.stack)
3. encryptedtextverify
4. ONNX texttest
"""

import torch
import torch.nn as nn
import crypten as ct
import sys

# textrandomtext
torch.manual_seed(42)

def test_cross_plaintext():
    """test Cross module(plaintext)"""
    print("\n" + "="*70)
    print("test 1: Cross module(plaintext)")
    print("="*70)
    
    # createtesttext
    b1 = torch.tensor([[1.0, 0.0, 0.0]])  # xtext
    b2 = torch.tensor([[0.0, 1.0, 0.0]])  # ytext
    expected = torch.tensor([[0.0, 0.0, 1.0]])  # ztext
    
    # text PyTorch text cross
    torch_result = torch.cross(b1, b2, dim=-1)
    
    # text CrypTen text Cross module
    cross_module = ct.nn.Cross(dim=-1)
    crypten_result = cross_module([b1, b2])
    
    # verifyresult
    print(f"input1 (b1): {b1}")
    print(f"input2 (b2): {b2}")
    print(f"torch.cross result: {torch_result}")
    print(f"crypten.nn.Cross result: {crypten_result}")
    print(f"expectedresult: {expected}")
    
    if torch.allclose(torch_result, crypten_result, atol=1e-6):
        print("✅ Cross moduletestpassed!")
        return True
    else:
        print("❌ Cross moduletestfailed!")
        return False


def test_cross_rotation_matrix():
    """test Cross textcompute"""
    print("\n" + "="*70)
    print("test 2: Cross textcompute")
    print("="*70)
    
    # text rotation_6d_to_matrix text
    rotation_6d = torch.tensor([[0.9, 0.1, 0.0, -0.1, 0.9, 0.2]])
    
    a1 = rotation_6d[..., :3]
    a2 = rotation_6d[..., 3:]
    
    # text-text
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    proj = (b1 * a2).sum(-1, keepdim=True)
    b2 = a2 - proj * b1
    b2 = torch.nn.functional.normalize(b2, dim=-1)
    
    # text torch.cross
    torch_b3 = torch.cross(b1, b2, dim=-1)
    
    # text CrypTen Cross
    cross_module = ct.nn.Cross(dim=-1)
    crypten_b3 = cross_module([b1, b2])
    
    print(f"b1 (text): {b1}")
    print(f"b2 (text): {b2}")
    print(f"torch.cross b3: {torch_b3}")
    print(f"crypten.nn.Cross b3: {crypten_b3}")
    
    if torch.allclose(torch_b3, crypten_b3, atol=1e-6):
        print("✅ Cross texttestpassed!")
        return True
    else:
        print("❌ Cross texttestfailed!")
        return False


def test_stack_plaintext():
    """test Stack module(plaintext)"""
    print("\n" + "="*70)
    print("test 3: Stack module(plaintext)")
    print("="*70)
    
    # createtesttext
    t1 = torch.tensor([[1.0, 2.0, 3.0]])
    t2 = torch.tensor([[4.0, 5.0, 6.0]])
    t3 = torch.tensor([[7.0, 8.0, 9.0]])
    
    # text torch.stack
    torch_result = torch.stack([t1, t2, t3], dim=-2)
    
    # text CrypTen Stack
    stack_module = ct.nn.Stack(dim=-2)
    crypten_result = stack_module([t1, t2, t3])
    
    print(f"inputtext1: {t1}")
    print(f"inputtext2: {t2}")
    print(f"inputtext3: {t3}")
    print(f"torch.stack result shape: {torch_result.shape}")
    print(f"torch.stack result:\n{torch_result}")
    print(f"crypten.nn.Stack result shape: {crypten_result.shape}")
    print(f"crypten.nn.Stack result:\n{crypten_result}")
    
    if torch.allclose(torch_result, crypten_result, atol=1e-6):
        print("✅ Stack moduletestpassed!")
        return True
    else:
        print("❌ Stack moduletestfailed!")
        return False


def test_onnx_conversion_cross():
    """test Cross text ONNX text"""
    print("\n" + "="*70)
    print("test 4: Cross module ONNX text")
    print("="*70)
    
    class CrossModel(nn.Module):
        def forward(self, x, y):
            return torch.cross(x, y, dim=-1)
    
    model = CrossModel()
    x = torch.randn(2, 3)
    y = torch.randn(2, 3)
    
    try:
        # text CrypTen
        crypten_model = ct.nn.from_pytorch(model, (x, y))
        print("✅ Cross ONNX textsuccess!")
        
        # testtext
        torch_output = model(x, y)
        crypten_output = crypten_model([x, y])
        
        print(f"PyTorch output: {torch_output}")
        print(f"CrypTen output: {crypten_output}")
        
        if torch.allclose(torch_output, crypten_output, atol=1e-4):
            print("✅ Cross text!")
            return True
        else:
            print("⚠️  Cross text")
            return False
    except Exception as e:
        print(f"❌ Cross ONNX textfailed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_onnx_conversion_stack():
    """test Stack text ONNX text"""
    print("\n" + "="*70)
    print("test 5: Stack module ONNX text")
    print("="*70)
    
    class StackModel(nn.Module):
        def forward(self, x, y, z):
            return torch.stack([x, y, z], dim=-2)
    
    model = StackModel()
    x = torch.randn(1, 3)
    y = torch.randn(1, 3)
    z = torch.randn(1, 3)
    
    try:
        # text CrypTen
        crypten_model = ct.nn.from_pytorch(model, (x, y, z))
        print("✅ Stack ONNX textsuccess!")
        
        # testtext
        torch_output = model(x, y, z)
        crypten_output = crypten_model([x, y, z])
        
        print(f"PyTorch output shape: {torch_output.shape}")
        print(f"CrypTen output shape: {crypten_output.shape}")
        
        if torch.allclose(torch_output, crypten_output, atol=1e-4):
            print("✅ Stack text!")
            return True
        else:
            print("⚠️  Stack text")
            return False
    except Exception as e:
        print(f"❌ Stack ONNX textfailed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_combined_rotation_matrix():
    """testtext(Cross + Stack)"""
    print("\n" + "="*70)
    print("test 6: text(Cross + Stack)")
    print("="*70)
    
    class RotationMatrixModel(nn.Module):
        def forward(self, rotation_6d):
            # 6D text 3x3 text
            a1 = rotation_6d[..., :3]
            a2 = rotation_6d[..., 3:]
            
            b1 = torch.nn.functional.normalize(a1, dim=-1)
            proj = (b1 * a2).sum(-1, keepdim=True)
            b2 = a2 - proj * b1
            b2 = torch.nn.functional.normalize(b2, dim=-1)
            b3 = torch.cross(b1, b2, dim=-1)
            
            rotation_matrix = torch.stack([b1, b2, b3], dim=-2)
            return rotation_matrix
    
    model = RotationMatrixModel()
    rotation_6d = torch.tensor([[0.9, 0.1, 0.0, -0.1, 0.9, 0.2]])
    
    try:
        # PyTorch output
        torch_output = model(rotation_6d)
        print(f"PyTorch text:\n{torch_output}")
        
        # text CrypTen
        crypten_model = ct.nn.from_pytorch(model, rotation_6d)
        crypten_output = crypten_model(rotation_6d)
        print(f"CrypTen text:\n{crypten_output}")
        
        if torch.allclose(torch_output, crypten_output, atol=1e-4):
            print("✅ texttestpassed!")
            return True
        else:
            print("⚠️  text")
            print(f"text: {(torch_output - crypten_output).abs().max()}")
            return False
    except Exception as e:
        print(f"❌ texttestfailed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """runtexttest"""
    print("\n" + "="*70)
    print("CrypTen Cross text Stack moduletesttext")
    print("="*70)
    
    # text CrypTen
    ct.init()
    
    results = []
    
    # runtexttest
    results.append(("Cross plaintext", test_cross_plaintext()))
    results.append(("Cross text", test_cross_rotation_matrix()))
    results.append(("Stack plaintext", test_stack_plaintext()))
    results.append(("Cross ONNX", test_onnx_conversion_cross()))
    results.append(("Stack ONNX", test_onnx_conversion_stack()))
    results.append(("text", test_combined_rotation_matrix()))
    
    # text
    print("\n" + "="*70)
    print("testtext")
    print("="*70)
    passed = 0
    failed = 0
    for name, result in results:
        status = "✅ passed" if result else "❌ failed"
        print(f"{name:20s}: {status}")
        if result:
            passed += 1
        else:
            failed += 1
    
    print("="*70)
    print(f"total: {passed + failed} texttest, {passed} textpassed, {failed} textfailed")
    print("="*70)
    
    if failed == 0:
        print("\n🎉 texttestpassed!Cross text Stack moduletext.")
        return 0
    else:
        print(f"\n⚠️  text {failed} texttestfailed,text.")
        return 1


if __name__ == "__main__":
    sys.exit(main())



