"""
Unit tests for img.py (Autoencoder module)
"""

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn

# Import module under test
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from img import (
    Autoencoder,
    ImageDataset,
    ConversationManager,
    denormalize,
    get_default_transform,
    save_model,
    load_model,
)


class TestAutoencoder:
    """Tests for the Autoencoder model."""
    
    def test_initialization(self):
        """Test that autoencoder initializes correctly."""
        model = Autoencoder(
            in_channels=3,
            encoder_channels=[8, 8],
            decoder_channels=[8, 8],
            latent_dim=512,
            image_size=128
        )
        
        assert model is not None
        assert isinstance(model, nn.Module)
        assert model.in_channels == 3
        assert model.image_size == 128
    
    def test_forward_pass(self):
        """Test forward pass with random input."""
        model = Autoencoder()
        
        # Create random input
        batch_size = 2
        x = torch.randn(batch_size, 3, 128, 128)
        
        # Forward pass
        with torch.no_grad():
            output, latent = model(x)
        
        # Check output shape matches input
        assert output.shape == x.shape
        assert latent.shape[0] == batch_size
    
    def test_encode_decode_consistency(self):
        """Test that encoding then decoding preserves information."""
        model = Autoencoder()
        model.eval()
        
        # Create random input
        x = torch.randn(1, 3, 128, 128)
        
        # Encode then decode
        with torch.no_grad():
            latent = model.encode(x)
            output = model.decode(latent)
        
        # Check shapes
        assert output.shape == x.shape
    
    def test_get_latent_size(self):
        """Test latent size calculation."""
        model = Autoencoder()
        size = model.get_latent_size()
        assert size == 512  # 8*8*8
    
    def test_weight_initialization(self):
        """Test that weights are initialized."""
        model = Autoencoder()
        
        # Check that weights are not zeros
        for name, param in model.named_parameters():
            if 'weight' in name and param.dim() > 1:
                assert param.abs().sum() > 0, f"{name} not initialized"


class TestImageDataset:
    """Tests for ImageDataset class."""
    
    def test_init_with_existing_directory(self):
        """Test dataset initialization with valid directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create some test images
            from PIL import Image
            for i in range(3):
                img = Image.new('RGB', (64, 64), color=(i * 50, i * 50, i * 50))
                img.save(os.path.join(tmpdir, f'test_{i}.png'))
            
            # Create dataset
            dataset = ImageDataset(tmpdir)
            
            assert len(dataset) == 3
    
    def test_init_with_nonexistent_directory(self):
        """Test dataset initialization with invalid directory."""
        with pytest.raises(FileNotFoundError):
            ImageDataset('/nonexistent/path')
    
    def test_init_with_no_images(self):
        """Test dataset initialization with empty directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(ValueError):
                ImageDataset(tmpdir)
    
    def test_getitem(self):
        """Test getting items from dataset."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test image
            from PIL import Image
            img = Image.new('RGB', (64, 64), color='red')
            img.save(os.path.join(tmpdir, 'test.png'))
            
            # Create dataset with transform
            transform = get_default_transform()
            dataset = ImageDataset(tmpdir, transform=transform)
            
            # Get item
            img_tensor, label = dataset[0]
            
            assert isinstance(img_tensor, torch.Tensor)
            assert img_tensor.shape == (3, 128, 128)  # After resize
            assert label == 0
    
    def test_max_images_limit(self):
        """Test that max_images parameter limits dataset size."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test images
            from PIL import Image
            for i in range(10):
                img = Image.new('RGB', (64, 64), color=(i * 20, i * 20, i * 20))
                img.save(os.path.join(tmpdir, f'test_{i}.png'))
            
            # Create dataset with limit
            dataset = ImageDataset(tmpdir, max_images=5)
            
            assert len(dataset) == 5


class TestDenormalize:
    """Tests for denormalize function."""
    
    def test_denormalize_output_range(self):
        """Test that denormalized tensor is in valid range."""
        # Create normalized tensor (mean=0, std=1)
        x = torch.randn(3, 64, 64)
        
        # Denormalize
        y = denormalize(x)
        
        # Should be approximately in [0, 1] range
        assert y.min() >= -0.5
        assert y.max() <= 1.5
    
    def test_denormalize_preserves_shape(self):
        """Test that denormalize preserves tensor shape."""
        x = torch.randn(3, 64, 64)
        y = denormalize(x)
        
        assert x.shape == y.shape


class TestTransforms:
    """Tests for transform functions."""
    
    def test_get_default_transform(self):
        """Test default transform creation."""
        transform = get_default_transform(image_size=64)
        
        assert transform is not None
        
        # Test with image
        from PIL import Image
        img = Image.new('RGB', (100, 100), color='blue')
        
        with torch.no_grad():
            tensor = transform(img)
        
        assert tensor.shape == (3, 64, 64)
        assert tensor.dtype == torch.float32


class TestModelSaveLoad:
    """Tests for model save/load functions."""
    
    def test_save_and_load_model(self):
        """Test that model can be saved and loaded."""
        original_model = Autoencoder()
        
        with tempfile.NamedTemporaryFile(suffix='.pth', delete=False) as f:
            path = f.name
        
        try:
            # Save model
            save_model(original_model, path)
            
            # Load model
            loaded_model = load_model(Autoencoder, path)
            
            # Compare weights
            for (n1, p1), (n2, p2) in zip(
                original_model.named_parameters(),
                loaded_model.named_parameters()
            ):
                assert n1 == n2
                assert torch.allclose(p1, p2)
                
        finally:
            # Cleanup
            if os.path.exists(path):
                os.remove(path)
    
    def test_save_load_with_optimizer(self):
        """Test saving model with optimizer state."""
        model = Autoencoder()
        import torch.optim as optim
        optimizer = optim.Adam(model.parameters())
        
        with tempfile.NamedTemporaryFile(suffix='.pth', delete=False) as f:
            path = f.name
        
        try:
            save_model(model, path, optimizer)
            
            # Load checkpoint
            checkpoint = torch.load(path, map_location='cpu')
            
            assert 'optimizer_state_dict' in checkpoint
            assert 'model_state_dict' in checkpoint
            
        finally:
            if os.path.exists(path):
                os.remove(path)


class TestEdgeCases:
    """Tests for edge cases and error handling."""
    
    def test_empty_input_to_encoder(self):
        """Test encoder with empty-like input."""
        model = Autoencoder()
        model.eval()
        
        # Very small input
        x = torch.randn(1, 3, 8, 8)
        
        with torch.no_grad():
            # Should handle gracefully
            latent = model.encode(x)
            output = model.decode(latent)
        
        assert output.shape[0] == 1
    
    def test_large_batch_size(self):
        """Test model with larger batch size."""
        model = Autoencoder()
        model.eval()
        
        x = torch.randn(32, 3, 128, 128)
        
        with torch.no_grad():
            output, latent = model(x)
        
        assert output.shape[0] == 32
        assert latent.shape[0] == 32
    
    def test_corrupt_image_handling(self):
        """Test that corrupt images are handled gracefully."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a "corrupt" image file (not valid PNG)
            corrupt_path = os.path.join(tmpdir, 'corrupt.png')
            with open(corrupt_path, 'w') as f:
                f.write("not a valid image")
            
            # Should not raise exception
            dataset = ImageDataset(tmpdir)
            img, label = dataset[0]
            
            # Should return a valid tensor (fallback black image)
            assert isinstance(img, torch.Tensor)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

