"""
CrypTentextmodule

includesDINOmodeltext:
- Cross: torch.crosstextCrypTentext
- Zeros: torch.zerostextCrypTentext
- CameraMatrix: textCrypTentext
"""

import torch
import torch.nn as nn
import crypten
from crypten.nn.module import Module


class Cross(nn.Module):
    """
    CrypTentext
    
    texttorch.cross(a, b, dim=-1)text
    text: cross(a, b) = [a2*b3-a3*b2, a3*b1-a1*b3, a1*b2-a2*b1]
    """
    
    SUPPORTS_PLAINTEXT_INPUTS = True
    
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim
    
    def forward(self, a, b):
        """
        computetext
        
        Args:
            a: text [..., 3] text [B, 3]
            b: text [..., 3] text [B, 3]
            
        Returns:
            cross: textresult [..., 3] text [B, 3]
        """
        # text
        a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2]
        b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2]
        
        # computetext
        cross_x = a2 * b3 - a3 * b2
        cross_y = a3 * b1 - a1 * b3
        cross_z = a1 * b2 - a2 * b1
        
        # text - textplaintexttext
        if crypten.is_encrypted_tensor(cross_x):
            # CrypTen: texttorch.stack,text
            cross = torch.stack([cross_x, cross_y, cross_z], dim=self.dim)
        else:
            cross = torch.stack([cross_x, cross_y, cross_z], dim=self.dim)
        
        return cross
    
    def encrypt(self, mode=True, src=0):
        self.encrypted = mode
        return self
    
    @staticmethod
    def from_onnx(attributes=None):
        if attributes is None:
            attributes = {}
        dim = attributes.get("dim", -1)
        return Cross(dim)


class Zeros(nn.Module):
    """
    CrypTentextcreatetext
    
    texttorch.zerostext,textcreatetext
    """
    
    SUPPORTS_PLAINTEXT_INPUTS = True
    
    def __init__(self, shape, device=None):
        super().__init__()
        self.shape = shape
        self.device = device
    
    def forward(self, input=None):
        """
        createtext
        
        Args:
            input: textinputtext,text
            
        Returns:
            zeros: text
        """
        if input is not None:
            # textinputtext
            shape = input.shape
            device = input.device
        else:
            shape = self.shape
            device = self.device
        
        # text1: textcreate(text)
        try:
            if hasattr(crypten, 'zeros'):
                return crypten.zeros(shape, device=device)
        except:
            pass
        
        # text2: textcreate
        try:
            # createtext,text
            dummy = torch.randn(shape, device=device)
            dummy_enc = crypten.cryptensor(dummy)
            zeros = dummy_enc - dummy_enc
            return zeros
        except:
            pass
        
        # text3: text
        try:
            # createtext
            zeros_1d = torch.zeros(shape[0], device=device)
            zeros_enc = crypten.cryptensor(zeros_1d)
            
            # text,textunsqueezetextexpand
            if len(shape) > 1:
                for i in range(1, len(shape)):
                    zeros_enc = zeros_enc.unsqueeze(-1)
                zeros_enc = zeros_enc.expand(shape)
            
            return zeros_enc
        except:
            raise RuntimeError("Failed to create zeros tensor in CrypTen")
    
    def encrypt(self, mode=True, src=0):
        self.encrypted = mode
        return self
    
    @staticmethod
    def from_onnx(attributes=None):
        if attributes is None:
            attributes = {}
        shape = attributes.get("shape", None)
        device = attributes.get("device", None)
        return Zeros(shape, device)


class CameraMatrix(nn.Module):
    """
    CrypTentext
    
    text4x4text [R T; 0 1]
    """
    
    SUPPORTS_PLAINTEXT_INPUTS = True
    
    def __init__(self):
        super().__init__()
    
    def forward(self, rotation_matrix, translation):
        """
        text
        
        Args:
            rotation_matrix: text [B, 3, 3]
            translation: text [B, 3]
            
        Returns:
            c2w: text [B, 4, 4]
        """
        batch_size = rotation_matrix.shape[0]
        device = rotation_matrix.device if hasattr(rotation_matrix, 'device') else None
        
        # text - textplaintexttext
        if crypten.is_encrypted_tensor(rotation_matrix):
            # text:textfunctiontextONNX ScatterNDtext
            # createtext [0, 0, 0, 1]
            zeros_3 = rotation_matrix[:, :1, :3] - rotation_matrix[:, :1, :3]  # createtext
            ones_1 = rotation_matrix[:, :1, :1] - rotation_matrix[:, :1, :1] + 1.0  # create1text
            
            # texttorch.cattext(CrypTentext)
            bottom_row = torch.cat([zeros_3, ones_1], dim=2)
            
            # text [R, T]
            trans_expanded = translation.unsqueeze(2)  # [B, 3, 1]
            top_row = torch.cat([rotation_matrix, trans_expanded], dim=2)
            
            # text
            c2w = torch.cat([top_row, bottom_row], dim=1)
        else:
            # plaintexttext:textfunctiontextONNX ScatterND
            # createtext [0, 0, 0, 1]
            zeros_3 = torch.zeros(batch_size, 1, 3, device=device)
            ones_1 = torch.ones(batch_size, 1, 1, device=device)
            bottom_row = torch.cat([zeros_3, ones_1], dim=2)
            
            # text [R, T]
            trans_expanded = translation.unsqueeze(2)  # [B, 3, 1]
            top_row = torch.cat([rotation_matrix, trans_expanded], dim=2)
            
            # text
            c2w = torch.cat([top_row, bottom_row], dim=1)
        
        return c2w
    
    def encrypt(self, mode=True, src=0):
        self.encrypted = mode
        return self
    
    @staticmethod
    def from_onnx(attributes=None):
        return CameraMatrix()


class Rotation6DToMatrix(nn.Module):
    """
    CrypTentext6Dtext
    
    textrotation_6d_to_matrixtext
    """
    
    SUPPORTS_PLAINTEXT_INPUTS = True
    
    def __init__(self):
        super().__init__()
    
    def forward(self, d6):
        """
        text6Dtext
        
        Args:
            d6: 6Dtext [B, 6]
            
        Returns:
            rotation_matrix: text [B, 3, 3]
        """
        # text3Dtext
        a1 = d6[..., :3]  # [B, 3]
        a2 = d6[..., 3:]  # [B, 3]
        
        # text1: F.normalize(a1) - textAbstext
        a1_norm_squared = (a1 * a1).sum(dim=-1, keepdim=True)
        a1_norm = (a1_norm_squared + 1e-12).sqrt()
        b1 = a1 / a1_norm
        
        # text2: Gram-Schmidttext
        dot_product = (b1 * a2).sum(dim=-1, keepdim=True)
        b2 = a2 - dot_product * b1
        
        # text3: F.normalize(b2) - textAbstext
        b2_norm_squared = (b2 * b2).sum(dim=-1, keepdim=True)
        b2_norm = (b2_norm_squared + 1e-12).sqrt()
        b2 = b2 / b2_norm
        
        # text4: torch.cross(b1, b2) - text
        # text: cross(a, b) = [a2*b3-a3*b2, a3*b1-a1*b3, a1*b2-a2*b1]
        b1_0, b1_1, b1_2 = b1[..., 0], b1[..., 1], b1[..., 2]
        b2_0, b2_1, b2_2 = b2[..., 0], b2[..., 1], b2[..., 2]
        
        b3_0 = b1_1 * b2_2 - b1_2 * b2_1
        b3_1 = b1_2 * b2_0 - b1_0 * b2_2
        b3_2 = b1_0 * b2_1 - b1_1 * b2_0
        
        b3 = torch.stack([b3_0, b3_1, b3_2], dim=-1)
        
        # text5: text - textplaintexttext
        if crypten.is_encrypted_tensor(b1):
            # texttorch.stack(CrypTentext)
            rotation_matrix = torch.stack([b1, b2, b3], dim=-2)
        else:
            rotation_matrix = torch.stack([b1, b2, b3], dim=-2)
        
        return rotation_matrix
    
    def encrypt(self, mode=True, src=0):
        self.encrypted = mode
        return self
    
    @staticmethod
    def from_onnx(attributes=None):
        return Rotation6DToMatrix()


class QuaternionToMatrix(nn.Module):
    """
    CrypTentext
    
    textquaternion_to_matrixtext
    """
    
    SUPPORTS_PLAINTEXT_INPUTS = True
    
    def __init__(self):
        super().__init__()
    
    def forward(self, quaternion):
        """
        text
        
        Args:
            quaternion: text [B, 4] (w, x, y, z)
            
        Returns:
            rotation_matrix: text [B, 3, 3]
        """
        # text1: F.normalize(quaternion) - textAbstext
        quat_norm_squared = (quaternion * quaternion).sum(dim=-1, keepdim=True)
        quat_norm = (quat_norm_squared + 1e-12).sqrt()
        quaternion = quaternion / quat_norm
        
        # text
        w = quaternion[..., 0]
        x = quaternion[..., 1]
        y = quaternion[..., 2]
        z = quaternion[..., 3]
        
        # computetext
        R00 = 1.0 - 2.0 * (y * y + z * z)
        R01 = 2.0 * (x * y - w * z)
        R02 = 2.0 * (x * z + w * y)
        
        R10 = 2.0 * (x * y + w * z)
        R11 = 1.0 - 2.0 * (x * x + z * z)
        R12 = 2.0 * (y * z - w * x)
        
        R20 = 2.0 * (x * z - w * y)
        R21 = 2.0 * (y * z + w * x)
        R22 = 1.0 - 2.0 * (x * x + y * y)
        
        # text - textplaintexttext
        if crypten.is_encrypted_tensor(R00):
            # texttorch.stack(CrypTentext)
            row0 = torch.stack([R00, R01, R02], dim=1)
            row1 = torch.stack([R10, R11, R12], dim=1)
            row2 = torch.stack([R20, R21, R22], dim=1)
            rotation_matrix = torch.stack([row0, row1, row2], dim=1)
        else:
            row0 = torch.stack([R00, R01, R02], dim=1)
            row1 = torch.stack([R10, R11, R12], dim=1)
            row2 = torch.stack([R20, R21, R22], dim=1)
            rotation_matrix = torch.stack([row0, row1, row2], dim=1)
        
        return rotation_matrix
    
    def encrypt(self, mode=True, src=0):
        self.encrypted = mode
        return self
    
    @staticmethod
    def from_onnx(attributes=None):
        return QuaternionToMatrix()
