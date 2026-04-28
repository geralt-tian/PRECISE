"""
text:text R - R text ONNX text
"""

import torch
import torch.nn as nn
import onnx
import io


# ============================================================================
# test1: R - R text
# ============================================================================

class ZeroConstructionV1(nn.Module):
    """text R - R text"""
    
    def forward(self, x):
        # x: [1, 3]
        zeros = x - x  # text
        return zeros


# ============================================================================
# test2: torch.zeros_like text
# ============================================================================

class ZeroConstructionV2(nn.Module):
    """text torch.zeros_like text"""
    
    def forward(self, x):
        # x: [1, 3]
        zeros = torch.zeros_like(x)
        return zeros


# ============================================================================
# test3: text0 text
# ============================================================================

class ZeroConstructionV3(nn.Module):
    """text0text"""
    
    def forward(self, x):
        # x: [1, 3]
        zeros = x * 0.0
        return zeros


# ============================================================================
# test4: text
# ============================================================================

class ZeroConstructionV4(nn.Module):
    """text"""
    
    def __init__(self):
        super().__init__()
        self.register_buffer('zeros', torch.zeros(1, 3))
    
    def forward(self, x):
        # x: [1, 3] (text,text)
        return self.zeros


def export_and_analyze(model, name):
    """text ONNX textanalysistext"""
    print("="*70)
    print(f"test: {name}")
    print("="*70)
    
    dummy_input = torch.randn(1, 3)
    
    # text ONNX
    f = io.BytesIO()
    try:
        torch.onnx.export(
            model,
            dummy_input,
            f,
            input_names=['input'],
            output_names=['output'],
            opset_version=11,
            do_constant_folding=False,  # text,text
        )
        
        f.seek(0)
        onnx_model = onnx.load(f)
        
        print("✅ ONNX textsuccess")
        print()
        
        # analysistext
        graph = onnx_model.graph
        print(f"text: {len(graph.node)}")
        print(f"inputtext: {len(graph.input)}")
        print(f"outputtext: {len(graph.output)}")
        print()
        
        print("text:")
        for i, node in enumerate(graph.node):
            print(f"  [{i}] {node.op_type}")
            print(f"      input: {list(node.input)}")
            print(f"      output: {list(node.output)}")
        print()
        
        # text
        print("textanalysis:")
        
        # text
        tensor_usage = {}
        for node in graph.node:
            for inp in node.input:
                if inp:
                    tensor_usage[inp] = tensor_usage.get(inp, 0) + 1
        
        # text(text)
        multi_use_tensors = {k: v for k, v in tensor_usage.items() if v > 1}
        if multi_use_tensors:
            print(f"  text: {multi_use_tensors}")
        else:
            print(f"  text")
        
        # text
        node_connections = []
        for i, node in enumerate(graph.node):
            for inp in node.input:
                for j, prev_node in enumerate(graph.node):
                    if inp in prev_node.output:
                        node_connections.append((j, i))
        
        print(f"  text: {len(node_connections)}")
        if node_connections:
            print(f"  text: {node_connections}")
        
        # text
        def has_cycle(connections, num_nodes):
            # text DFS text
            adj = {i: [] for i in range(num_nodes)}
            for src, dst in connections:
                adj[src].append(dst)
            
            visited = set()
            rec_stack = set()
            
            def dfs(node):
                visited.add(node)
                rec_stack.add(node)
                
                for neighbor in adj[node]:
                    if neighbor not in visited:
                        if dfs(neighbor):
                            return True
                    elif neighbor in rec_stack:
                        return True
                
                rec_stack.remove(node)
                return False
            
            for node in range(num_nodes):
                if node not in visited:
                    if dfs(node):
                        return True
            return False
        
        if has_cycle(node_connections, len(graph.node)):
            print(f"  ⚠️ text!")
        else:
            print(f"  ✓ text")
        
    except Exception as e:
        print(f"❌ ONNX textfailed: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print()


def main():
    print("="*70)
    print("text:text ONNX texteffect")
    print("="*70)
    print()
    
    models = [
        (ZeroConstructionV1(), "text1: R - R(text)"),
        (ZeroConstructionV2(), "text2: torch.zeros_like"),
        (ZeroConstructionV3(), "text3: R * 0"),
        (ZeroConstructionV4(), "text4: text(register_buffer)"),
    ]
    
    for model, name in models:
        model.eval()
        export_and_analyze(model, name)
    
    print("="*70)
    print("text")
    print("="*70)
    print()
    print("text:")
    print("  1. R - R text ONNX textcreatetextinputtext")
    print("  2. text ONNX optimizationtext CrypTen text")
    print("  3. torch.zeros_like text")
    print()


if __name__ == "__main__":
    main()



