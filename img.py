"""
Image Autoencoder Module for MikanGPT

This module provides an autoencoder model for image compression and generation.
Refactored with proper architecture, error handling, and logging.
"""

import logging
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.io import write_png

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Autoencoder(nn.Module):
    """
    Improved Autoencoder for image compression.
    
    Architecture:
    - Encoder: Conv2d -> PReLU -> Conv2d -> PReLU
    - Decoder: ConvTranspose2d -> PReLU -> ConvTranspose2d -> Sigmoid
    
    Features:
    - Proper weight initialization
    - Batch normalization for stable training
    - Gradient clipping support
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        encoder_channels: List[int] = [8, 8],
        decoder_channels: List[int] = [8, 8],
        latent_dim: int = 512,
        image_size: int = 128
    ):
        super(Autoencoder, self).__init__()
        
        self.in_channels = in_channels
        self.image_size = image_size
        
        # Calculate encoder output size
        encoder_output_size = image_size // (4 * 4)  # Two stride-4 convolutions
        self.encoder_output_size = encoder_output_size
        self.encoder_final_channels = encoder_channels[-1]
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, encoder_channels[0], kernel_size=5, stride=4, padding=2),
            nn.BatchNorm2d(encoder_channels[0]),
            nn.PReLU(),
            nn.Conv2d(encoder_channels[0], encoder_channels[1], kernel_size=5, stride=4, padding=2),
            nn.BatchNorm2d(encoder_channels[1]),
            nn.PReLU(),
        )
        
        # Calculate flattened dimension
        self.flat_dim = encoder_channels[-1] * encoder_output_size * encoder_output_size
        
        # Latent space projection
        self.fc_encode = nn.Linear(self.flat_dim, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, self.flat_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(encoder_channels[-1], decoder_channels[0], kernel_size=6, stride=4, padding=1),
            nn.BatchNorm2d(decoder_channels[0]),
            nn.PReLU(),
            nn.ConvTranspose2d(decoder_channels[0], decoder_channels[-1], kernel_size=6, stride=4, padding=1),
            nn.Sigmoid(),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using He initialization for Conv layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode image to latent representation."""
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        x = self.fc_encode(x)
        return x
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent representation to image."""
        x = self.fc_decode(z)
        x = x.view(x.size(0), self.encoder_final_channels, 
                   self.encoder_output_size, self.encoder_output_size)
        x = self.decoder(x)
        return x
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass: encode then decode."""
        z = self.encode(x)
        x_recon = self.decode(z)
        return x_recon, z
    
    def get_latent_size(self) -> int:
        """Return the size of the latent representation per image."""
        return 8 * 8 * 8  # For original architecture


class ImageDataset(Dataset):
    """
    Dataset for loading and transforming images.
    
    Features:
    - Supports PNG images
    - Automatic image resizing
    - Configurable transforms
    - Error handling for corrupt files
    """
    
    def __init__(
        self,
        img_path: str,
        transform: Optional[transforms.Compose] = None,
        max_images: Optional[int] = None
    ):
        self.img_path = Path(img_path)
        self.transform = transform
        self.max_images = max_images
        
        if not self.img_path.exists():
            raise FileNotFoundError(f"Image directory not found: {img_path}")
        
        # Get all PNG files
        self.image_paths = sorted([
            p for p in self.img_path.glob('*.png')
            if p.is_file()
        ])
        
        if not self.image_paths:
            raise ValueError(f"No PNG images found in {img_path}")
        
        # Limit number of images if specified
        if max_images:
            self.image_paths = self.image_paths[:max_images]
        
        logger.info(f"Loaded {len(self.image_paths)} images from {img_path}")
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path = self.image_paths[idx]
        
        try:
            img = Image.open(path).convert('RGB')
        except Exception as e:
            logger.warning(f"Failed to load image {path}: {e}")
            # Return a black image as fallback
            img = Image.new('RGB', (128, 128), (0, 0, 0))
        
        if self.transform is not None:
            img = self.transform(img)
        
        return img, 0  # Label is not used in this implementation


def get_default_transform(image_size: int = 128) -> transforms.Compose:
    """Get default image transform pipeline."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet mean
            std=[0.229, 0.224, 0.225]    # ImageNet std
        )
    ])


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """Denormalize a tensor using ImageNet statistics."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return tensor * std + mean


def save_model(model: nn.Module, path: str, optimizer: Optional[optim.Optimizer] = None) -> None:
    """
    Save model with optional optimizer state.
    
    Args:
        model: PyTorch model to save
        path: Path to save checkpoint
        optimizer: Optional optimizer to save state
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_architecture': model.__class__.__name__,
    }
    
    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    
    torch.save(checkpoint, path)
    logger.info(f"Model saved to {path}")


def load_model(
    model_class: type, 
    path: str, 
    device: Optional[torch.device] = None
) -> nn.Module:
    """
    Load model from checkpoint.
    
    Args:
        model_class: Model class to instantiate
        path: Path to checkpoint
        device: Device to load model on
        
    Returns:
        Loaded model
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if not Path(path).exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    
    # Load checkpoint
    checkpoint = torch.load(path, map_location=device)
    
    # Recreate model with saved architecture info if available
    if 'model_architecture' in checkpoint:
        logger.info(f"Loading {checkpoint['model_architecture']}")
    
    model = model_class()
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    logger.info(f"Model loaded from {path}")
    return model


def train_autoencoder(
    model: Optional[Autoencoder] = None,
    img_dir: str = "./img",
    model_path: str = "./autoencoder.pth",
    epochs: int = 500,
    batch_size: int = 1,
    learning_rate: float = 0.001,
    image_size: int = 128,
    device: Optional[torch.device] = None,
    log_interval: int = 10,
    save_interval: int = 50
) -> Autoencoder:
    """
    Train the autoencoder model.
    
    Args:
        model: Model to train (or None to create new one)
        img_dir: Directory containing training images
        model_path: Path to save/load model checkpoint
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        image_size: Input image size
        device: Device to train on
        log_interval: Logging interval (batches)
        save_interval: Model saving interval (epochs)
        
    Returns:
        Trained model
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    logger.info(f"Using device: {device}")
    
    # Initialize or load model
    if model is None:
        model = Autoencoder(image_size=image_size)
    model = model.to(device)
    
    # Create dataset and dataloader
    transform = get_default_transform(image_size)
    try:
        trainset = ImageDataset(img_dir, transform=transform)
    except (FileNotFoundError, ValueError) as e:
        logger.error(f"Failed to create dataset: {e}")
        raise
    
    trainloader = DataLoader(
        trainset, 
        batch_size=batch_size,
        shuffle=True,
        num_workers=0  # Set to >0 for multiprocessing
    )
    
    # Loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )
    
    logger.info(f"Starting training for {epochs} epochs")
    logger.info(f"Dataset size: {len(trainset)} images")
    
    best_loss = float('inf')
    
    for epoch in range(epochs):
        running_loss = 0.0
        epoch_loss = 0.0
        num_batches = 0
        
        for i, (inputs, _) in enumerate(trainloader, 0):
            inputs = inputs.to(device)
            
            # Forward pass
            outputs, _ = model(inputs)
            loss = criterion(outputs, inputs)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            running_loss += loss.item()
            epoch_loss += loss.item()
            num_batches += 1
            
            if i % log_interval == log_interval - 1:
                avg_loss = running_loss / log_interval
                logger.info(f'Epoch [{epoch + 1}, Batch {i + 1}] Loss: {avg_loss:.6f}')
                running_loss = 0.0
        
        # Calculate epoch loss
        avg_epoch_loss = epoch_loss / num_batches if num_batches > 0 else 0
        scheduler.step(avg_epoch_loss)
        
        # Log epoch summary
        logger.info(f'Epoch [{epoch + 1}/{epochs}] Average Loss: {avg_epoch_loss:.6f}')
        
        # Save best model
        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            save_model(model, model_path.replace('.pth', '_best.pth'), optimizer)
            logger.info(f'New best model saved (loss: {best_loss:.6f})')
        
        # Save periodic checkpoint
        if (epoch + 1) % save_interval == 0:
            save_model(model, f"{model_path.replace('.pth', '')}_epoch_{epoch + 1}.pth", optimizer)
    
    # Save final model
    save_model(model, model_path, optimizer)
    logger.info('Finished Training')
    
    return model


def encode_image(
    image_path: Optional[str] = None,
    image_data: Optional[torch.Tensor] = None,
    model: Optional[Autoencoder] = None,
    model_path: str = "./autoencoder.pth",
    device: Optional[torch.device] = None
) -> str:
    """
    Encode an image to a latent representation string.
    
    Args:
        image_path: Path to image file (or None if image_data provided)
        image_data: Pre-loaded image tensor (or None if image_path provided)
        model: Autoencoder model (or None to load from checkpoint)
        model_path: Path to model checkpoint
        
    Returns:
        Comma-separated string of latent values
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model if not provided
    if model is None:
        model = load_model(Autoencoder, model_path, device)
    model.eval()
    
    if image_data is not None:
        # Use provided tensor
        if isinstance(image_data, np.ndarray):
            image_data = torch.from_numpy(image_data).float()
        inputs = image_data.unsqueeze(0).to(device) if len(image_data.shape) == 3 else image_data.to(device)
    elif image_path is not None:
        # Load and preprocess image
        transform = get_default_transform()
        img = Image.open(image_path).convert('RGB')
        inputs = transform(img).unsqueeze(0).to(device)
    else:
        raise ValueError("Either image_path or image_data must be provided")
    
    # Encode
    with torch.no_grad():
        latent = model.encode(inputs)
        latent = latent.squeeze().cpu().numpy()
    
    # Convert to string
    latent_list = [int(x) for x in latent]
    return ','.join(map(str, latent_list))


def decode_image(
    latent_string: str,
    model: Optional[Autoencoder] = None,
    model_path: str = "./autoencoder.pth",
    output_path: Optional[str] = "./tmp.png",
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Decode a latent representation to an image.
    
    Args:
        latent_string: Comma-separated latent values
        model: Autoencoder model (or None to load from checkpoint)
        model_path: Path to model checkpoint
        output_path: Path to save output image (or None to not save)
        
    Returns:
        Decoded image tensor
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model if not provided
    if model is None:
        model = load_model(Autoencoder, model_path, device)
    model.eval()
    
    # Parse latent string
    latent_values = [float(x) for x in latent_string.split(',')]
    latent_tensor = torch.tensor([latent_values], dtype=torch.float32).to(device)
    
    # Decode
    with torch.no_grad():
        output = model.decode(latent_tensor)
    
    # Denormalize and convert to uint8
    output = denormalize(output.squeeze())
    output = (output.clamp(0, 1) * 255).to(torch.uint8)
    
    # Save if path provided
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        write_png(input=output.unsqueeze(0), filename=output_path)
        logger.info(f"Decoded image saved to {output_path}")
    
    return output


def test_autoencoder(
    model_path: str = "./autoencoder.pth",
    cache_dir: str = "./cache",
    output_path: str = "./tmp.png",
    device: Optional[torch.device] = None
) -> None:
    """
    Test the autoencoder on cache images.
    
    Args:
        model_path: Path to model checkpoint
        cache_dir: Directory containing test images
        output_path: Path to save test output
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = load_model(Autoencoder, model_path, device)
    model.eval()
    
    # Load test images
    transform = get_default_transform()
    try:
        testset = ImageDataset(cache_dir, transform=transform)
        testloader = DataLoader(testset, batch_size=1, shuffle=False)
    except (FileNotFoundError, ValueError) as e:
        logger.error(f"Failed to load test dataset: {e}")
        return
    
    # Test on first image
    with torch.no_grad():
        for i, (images, _) in enumerate(testloader):
            if i >= 1:  # Only test first image
                break
            
            images = images.to(device)
            outputs, _ = model(images)
            
            # Denormalize and save
            output_img = denormalize(outputs[0]).cpu()
            output_img = (output_img.clamp(0, 1) * 255).to(torch.uint8)
            
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            write_png(input=output_img.unsqueeze(0), filename=output_path)
            logger.info(f"Test output saved to {output_path}")


# Legacy compatibility functions
def train():
    """Legacy training function - use train_autoencoder() instead."""
    logger.warning("Using deprecated train() function. Use train_autoencoder() instead.")
    train_autoencoder()


def test():
    """Legacy test function - use test_autoencoder() instead."""
    logger.warning("Using deprecated test() function. Use test_autoencoder() instead.")
    test_autoencoder()


def encode_img(data=None, net=None):
    """Legacy encode function - use encode_image() instead."""
    logger.warning("Using deprecated encode_img() function. Use encode_image() instead.")
    return encode_image(image_data=data, model=net)


def decode_img(text, net=None):
    """Legacy decode function - use decode_image() instead."""
    logger.warning("Using deprecated decode_img() function. Use decode_image() instead.")
    return decode_image(latent_string=text, model=net)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Autoencoder Training and Testing")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--test", action="store_true", help="Test the model")
    parser.add_argument("--encode", type=str, metavar="IMAGE_PATH", help="Encode an image")
    parser.add_argument("--decode", type=str, metavar="LATENT_STRING", help="Decode latent string to image")
    
    args = parser.parse_args()
    
    if args.train:
        train_autoencoder()
    elif args.test:
        test_autoencoder()
    elif args.encode:
        result = encode_image(image_path=args.encode)
        print(f"Encoded latent: {result[:100]}..." if len(result) > 100 else f"Encoded latent: {result}")
    elif args.decode:
        decode_image(latent_string=args.decode)
    else:
        parser.print_help()

