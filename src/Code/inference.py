import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import argparse
from pathlib import Path
import cv2
from typing import Optional, Union, List
from torchvision import transforms
import matplotlib.pyplot as plt

from model import DenseNetUNetSeg


class SegmentationInference:
    """
    Inference wrapper for DenseNet U-Net segmentation model.
    """
    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[str] = None,
        img_size: Optional[tuple] = None,
        threshold: float = 0.5,
    ):
        """
        Args:
            checkpoint_path: Path to model checkpoint (.pth file)
            device: Device to run inference on ('cuda', 'cpu', or None for auto)
            img_size: Resize input images to (height, width). None = no resize
            threshold: Threshold for binary mask (default: 0.5)
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.img_size = img_size
        self.threshold = threshold
        
        # Load model
        print(f"Loading model from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Initialize model
        self.model = DenseNetUNetSeg(
            in_channels=3,
            out_channels=1,
            pretrained=False,  # We're loading trained weights
        )
        
        # Load weights (handle both raw state_dict and checkpoint dict)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model.to(self.device)
        self.model.eval()
        print(f"Model loaded successfully on {self.device}")
        
        # Image preprocessing
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    
    def preprocess(self, image: Union[str, Path, np.ndarray, Image.Image]) -> torch.Tensor:
        """
        Preprocess image for inference.
        
        Args:
            image: Input image (path, numpy array, or PIL Image)
            
        Returns:
            Preprocessed tensor (1, 3, H, W)
        """
        # Load image if path provided
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # Store original size for later
        original_size = image.size  # (W, H)
        
        # Resize if specified
        if self.img_size is not None:
            image = image.resize((self.img_size[1], self.img_size[0]), Image.BILINEAR)
        
        # Convert to tensor and normalize
        img_tensor = transforms.ToTensor()(image)  # (3, H, W)
        img_tensor = self.normalize(img_tensor)
        img_tensor = img_tensor.unsqueeze(0)  # (1, 3, H, W)
        
        return img_tensor, original_size
    
    @torch.no_grad()
    def predict(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        return_probs: bool = False,
    ) -> np.ndarray:
        """
        Run inference on a single image.
        
        Args:
            image: Input image
            return_probs: If True, return probability map; else return binary mask
            
        Returns:
            Segmentation mask as numpy array (H, W)
        """
        img_tensor, original_size = self.preprocess(image)
        img_tensor = img_tensor.to(self.device)
        
        # Forward pass
        logits = self.model(img_tensor)  # (1, 1, H, W)
        probs = torch.sigmoid(logits)
        
        # Resize to original size
        if self.img_size is not None:
            probs = F.interpolate(
                probs,
                size=(original_size[1], original_size[0]),  # (H, W)
                mode='bilinear',
                align_corners=False
            )
        
        # Convert to numpy
        probs = probs.squeeze().cpu().numpy()  # (H, W)
        
        if return_probs:
            return probs
        else:
            return (probs > self.threshold).astype(np.uint8)
    
    @torch.no_grad()
    def predict_batch(
        self,
        images: List[Union[str, Path, np.ndarray, Image.Image]],
        return_probs: bool = False,
    ) -> List[np.ndarray]:
        """
        Run inference on multiple images.
        
        Args:
            images: List of input images
            return_probs: If True, return probability maps; else return binary masks
            
        Returns:
            List of segmentation masks
        """
        results = []
        for image in images:
            mask = self.predict(image, return_probs=return_probs)
            results.append(mask)
        return results


def visualize_result(
    image: Union[str, Path, np.ndarray],
    mask: np.ndarray,
    save_path: Optional[str] = None,
    alpha: float = 0.5,
):
    """
    Visualize segmentation result overlaid on original image.
    
    Args:
        image: Original image
        mask: Binary mask (H, W)
        save_path: Path to save visualization (if None, displays with plt.show())
        alpha: Transparency of overlay
    """
    # Load image if path
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img = image.copy()
    
    # Ensure mask is same size as image
    if mask.shape[:2] != img.shape[:2]:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    
    # Create colored overlay
    overlay = img.copy()
    overlay[mask > 0] = [255, 0, 0]  # Red for segmented regions
    
    # Blend
    result = cv2.addWeighted(img, 1 - alpha, overlay, alpha, 0)
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(img)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    axes[1].imshow(mask, cmap='gray')
    axes[1].set_title('Segmentation Mask')
    axes[1].axis('off')
    
    axes[2].imshow(result)
    axes[2].set_title('Overlay')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='DenseNet U-Net Segmentation Inference')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint (.pth file)')
    parser.add_argument('--input', type=str, required=True,
                        help='Input image path or directory')
    parser.add_argument('--output', type=str, default='./output',
                        help='Output directory for masks (default: ./output)')
    parser.add_argument('--img-size', type=int, nargs=2, default=None,
                        help='Resize input images to (height width), e.g., --img-size 480 640')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Threshold for binary mask (default: 0.5)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda/cpu, default: auto)')
    parser.add_argument('--visualize', action='store_true',
                        help='Generate visualization images')
    parser.add_argument('--save-probs', action='store_true',
                        help='Save probability maps instead of binary masks')
    
    args = parser.parse_args()
    
    # Initialize inference
    img_size = tuple(args.img_size) if args.img_size else None
    inferencer = SegmentationInference(
        checkpoint_path=args.checkpoint,
        device=args.device,
        img_size=img_size,
        threshold=args.threshold,
    )
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get input images
    input_path = Path(args.input)
    if input_path.is_file():
        image_paths = [input_path]
    elif input_path.is_dir():
        image_paths = list(input_path.glob('*.jpg')) + \
                     list(input_path.glob('*.jpeg')) + \
                     list(input_path.glob('*.png'))
    else:
        raise ValueError(f"Input path {input_path} is not a file or directory")
    
    print(f"Found {len(image_paths)} images to process")
    
    # Process each image
    for img_path in image_paths:
        print(f"Processing {img_path.name}...")
        
        # Run inference
        mask = inferencer.predict(img_path, return_probs=args.save_probs)
        
        # Save mask
        if args.save_probs:
            # Save as float32 numpy array
            mask_path = output_dir / f"{img_path.stem}_prob.npy"
            np.save(mask_path, mask)
            print(f"  Saved probability map to {mask_path}")
            
            # Also save visualization
            mask_vis = (mask * 255).astype(np.uint8)
            mask_img_path = output_dir / f"{img_path.stem}_prob.png"
            cv2.imwrite(str(mask_img_path), mask_vis)
        else:
            # Save binary mask as image
            mask_path = output_dir / f"{img_path.stem}_mask.png"
            cv2.imwrite(str(mask_path), mask * 255)
            print(f"  Saved mask to {mask_path}")
        
        # Visualize if requested
        if args.visualize:
            vis_path = output_dir / f"{img_path.stem}_overlay.png"
            visualize_result(img_path, mask, save_path=vis_path)
    
    print(f"\nInference complete! Results saved to {output_dir}")


if __name__ == '__main__':
    main()


